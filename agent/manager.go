package agent

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"maps"
	"sync"
	"time"

	"github.com/viam-modules/chat-agent/agent/llm"
	"github.com/viam-modules/chat-agent/agent/store"
)

// Manager owns the sessions loaded in this process.
type Manager struct {
	store store.Store

	mu       sync.Mutex
	cfg      Config
	sessions map[string]*Session
	lastUse  map[string]time.Time
	loading  map[string]chan struct{}
}

// NewManager returns a manager persisting to st.
func NewManager(cfg Config, st store.Store) *Manager {
	return &Manager{cfg: cfg.withDefaults(), store: st, sessions: map[string]*Session{}, lastUse: map[string]time.Time{}, loading: map[string]chan struct{}{}}
}

// Config returns the effective configuration.
func (m *Manager) Config() Config {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cfg
}

// Store returns the persistence backend.
func (m *Manager) Store() store.Store { return m.store }

// Reconfigure swaps in new settings for new turns. Loaded sessions keep
// their model client until SetModel, and their tool set.
func (m *Manager) Reconfigure(cfg Config) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cfg = cfg.withDefaults()
}

// CreateOptions describe a new session.
type CreateOptions struct {
	// Title is a name chosen by the user: automatic titling never
	// replaces it. Leave it empty to have the model name the session.
	Title string `json:"title"`
	Owner string `json:"owner"`
	Model string `json:"model"`
	// Instructions are fixed session context added to the system prompt.
	Instructions string `json:"instructions"`
	// Ext seeds the header's extension fields.
	Ext map[string]any `json:"-"`
	// Workspace, if set, builds the session's workspace once the session
	// (and its id) exists, before anything is stored.
	Workspace func(s *Session) (Workspace, error) `json:"-"`
}

// NewID returns a random session id.
func NewID() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// Create makes a new session.
func (m *Manager) Create(ctx context.Context, opts CreateOptions) (*Session, error) {
	cfg := m.Config()
	model, err := cfg.ResolveModel(opts.Model)
	if err != nil {
		return nil, err
	}
	now := time.Now().UTC()
	title := CleanTitle(opts.Title)
	source := ""
	if title != "" {
		source = store.TitleUser
	}
	s := m.newSession(store.Session{
		ID:           NewID(),
		Title:        title,
		TitleSource:  source,
		Owner:        opts.Owner,
		Model:        model.Name,
		Status:       StatusIdle,
		Created:      now,
		Updated:      now,
		Instructions: opts.Instructions,
		Ext:          maps.Clone(opts.Ext),
	}, model)
	if opts.Workspace != nil {
		ws, err := opts.Workspace(s)
		if err != nil {
			s.w.close()
			return nil, err
		}
		s.setWorkspace(&cfg, ws)
	}
	s.mu.Lock()
	created := map[string]any{"status": StatusIdle, "created": true}
	s.updateExtLocked()
	for k, v := range s.doc.Ext {
		if _, taken := created[k]; !taken {
			created[k] = v
		}
	}
	s.emitLocked(EvStatus, created)
	s.checkpointLocked()
	s.mu.Unlock()

	m.mu.Lock()
	m.sessions[s.doc.ID] = s
	m.lastUse[s.doc.ID] = time.Now()
	m.mu.Unlock()
	return s, nil
}

func (m *Manager) newSession(doc store.Session, model *Model) *Session {
	cfg := m.Config()
	s := &Session{
		mgr:    m,
		w:      newWriter(cfg.Logf),
		doc:    doc,
		model:  model,
		notify: make(chan struct{}),
	}
	s.setWorkspace(&cfg, nil)
	return s
}

func (s *Session) setWorkspace(cfg *Config, ws Workspace) {
	s.ws = ws
	s.tools = append([]*Tool(nil), cfg.Tools...)
	if ws != nil {
		s.tools = append(s.tools, ws.Tools()...)
	}
}

// Peek returns a session only if it is already loaded.
func (m *Manager) Peek(id string) (*Session, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	s, ok := m.sessions[id]
	return s, ok
}

// Get returns a session, loading it from storage if needed.
func (m *Manager) Get(ctx context.Context, id string) (*Session, error) {
	for {
		m.mu.Lock()
		if s, ok := m.sessions[id]; ok {
			m.lastUse[id] = time.Now()
			m.mu.Unlock()
			return s, nil
		}
		if ch, ok := m.loading[id]; ok {
			m.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		ch := make(chan struct{})
		m.loading[id] = ch
		m.mu.Unlock()

		s, err := m.load(ctx, id)
		m.mu.Lock()
		delete(m.loading, id)
		if err == nil {
			m.sessions[id] = s
			m.lastUse[id] = time.Now()
		}
		close(ch)
		m.mu.Unlock()
		return s, err
	}
}

func (m *Manager) load(ctx context.Context, id string) (*Session, error) {
	cfg := m.Config()
	doc, err := m.store.GetSession(ctx, id)
	if err != nil {
		return nil, err
	}
	msgs, err := m.store.LoadMessages(ctx, id)
	if err != nil {
		return nil, err
	}
	model, err := cfg.ResolveModel(doc.Model)
	if err != nil {
		// The model may have been removed from config; fall back.
		if model, err = cfg.ResolveModel(""); err != nil {
			return nil, err
		}
		doc.Model = model.Name
	}
	if doc.Status == StatusRunning {
		// The process died mid-run.
		doc.Status = StatusIdle
	}
	msgs = RepairHistory(msgs)
	s := m.newSession(*doc, model)
	s.msgs = msgs
	s.persisted = len(msgs)
	if cfg.LoadWorkspace != nil {
		ws, err := cfg.LoadWorkspace(ctx, s)
		if err != nil {
			s.w.close()
			return nil, err
		}
		s.setWorkspace(&cfg, ws)
	}
	return s, nil
}

// RepairHistory makes sure every tool call has a result, which a crash
// mid-tool could leave missing (most APIs reject such a history).
func RepairHistory(msgs []llm.Message) []llm.Message {
	out := make([]llm.Message, 0, len(msgs))
	for i := 0; i < len(msgs); i++ {
		m := msgs[i]
		out = append(out, m)
		if m.Role != llm.RoleAssistant || len(m.ToolCalls) == 0 {
			continue
		}
		have := map[string]bool{}
		j := i + 1
		for ; j < len(msgs) && msgs[j].Role == llm.RoleTool; j++ {
			have[msgs[j].ToolCallID] = true
			out = append(out, msgs[j])
		}
		for _, tc := range m.ToolCalls {
			if !have[tc.ID] {
				out = append(out, llm.Message{Role: llm.RoleTool, ToolCallID: tc.ID, Name: tc.Name, Content: "interrupted: the agent restarted before this tool finished"})
			}
		}
		i = j - 1
	}
	return out
}

// List returns stored sessions, newest first, with live status for loaded
// ones.
func (m *Manager) List(ctx context.Context, f store.ListFilter) ([]store.Session, error) {
	docs, err := m.store.ListSessions(ctx, f)
	if err != nil {
		return nil, err
	}
	out := make([]store.Session, len(docs))
	m.mu.Lock()
	loaded := maps.Clone(m.sessions)
	m.mu.Unlock()
	for i, d := range docs {
		if s, ok := loaded[d.ID]; ok {
			out[i] = s.Info()
		} else {
			out[i] = *d
		}
	}
	return out, nil
}

// Delete removes a session and all its stored state.
func (m *Manager) Delete(ctx context.Context, id string) error {
	m.mu.Lock()
	s := m.sessions[id]
	delete(m.sessions, id)
	delete(m.lastUse, id)
	m.mu.Unlock()
	if s != nil {
		_ = s.close(ctx)
	}
	return m.store.DeleteSession(ctx, id)
}

// Unload flushes a session and drops it from memory (it stays stored).
func (m *Manager) Unload(ctx context.Context, id string) error {
	m.mu.Lock()
	s := m.sessions[id]
	if s != nil && s.Running() {
		m.mu.Unlock()
		return ErrBusy
	}
	delete(m.sessions, id)
	delete(m.lastUse, id)
	m.mu.Unlock()
	if s == nil {
		return nil
	}
	return s.close(ctx)
}

// Close flushes and stops every loaded session.
func (m *Manager) Close(ctx context.Context) error {
	m.mu.Lock()
	ss := make([]*Session, 0, len(m.sessions))
	for _, s := range m.sessions {
		ss = append(ss, s)
	}
	m.sessions = map[string]*Session{}
	m.lastUse = map[string]time.Time{}
	m.mu.Unlock()
	var errs []error
	for _, s := range ss {
		if err := s.close(ctx); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// Loaded returns the ids of sessions in memory.
func (m *Manager) Loaded() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []string
	for id := range m.sessions {
		out = append(out, id)
	}
	return out
}

// UnloadIdle unloads sessions not used (created, fetched with Get, or
// running) for longer than idle. They stay stored and reload on next use.
func (m *Manager) UnloadIdle(ctx context.Context, idle time.Duration) {
	if idle <= 0 {
		return
	}
	m.mu.Lock()
	var stale []string
	for id, s := range m.sessions {
		if s.Running() {
			m.lastUse[id] = time.Now()
			continue
		}
		if time.Since(m.lastUse[id]) > idle {
			stale = append(stale, id)
		}
	}
	m.mu.Unlock()
	for _, id := range stale {
		if err := m.Unload(ctx, id); err != nil && !errors.Is(err, ErrBusy) {
			m.Config().Logf("agent: unloading idle session %s: %v", id, err)
		}
	}
}

// RunIdleUnloader calls UnloadIdle every minute until ctx is done. idle
// is read on each pass, so it can change.
func (m *Manager) RunIdleUnloader(ctx context.Context, idle func() time.Duration) {
	t := time.NewTicker(time.Minute)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			m.UnloadIdle(ctx, idle())
		}
	}
}
