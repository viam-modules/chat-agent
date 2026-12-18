package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/viam-modules/chat-agent/agent/llm"
	"github.com/viam-modules/chat-agent/agent/store"
)

// Session states.
const (
	StatusIdle      = "idle"
	StatusRunning   = "running"
	StatusError     = "error"
	StatusCancelled = "cancelled"
)

// Event types.
const (
	EvUser       = "user"
	EvAssistant  = "assistant"
	EvToolCall   = "tool_call"
	EvToolResult = "tool_result"
	EvStatus     = "status"
	EvError      = "error"
	EvCompact    = "compact"
	EvDeleted    = "deleted"
	EvTitle      = "title"
)

const eventRing = 2000

// Session is one agent conversation.
type Session struct {
	mgr *Manager
	w   *writer
	ws  Workspace // may be nil

	mu        sync.Mutex
	doc       store.Session
	msgs      []llm.Message
	persisted int // messages already queued for storage
	model     *Model
	tools     []*Tool
	running   bool
	titling   bool // an automatic title is being generated
	cancel    context.CancelFunc
	runDone   chan struct{}
	pending   []string
	partial   strings.Builder
	reasoning strings.Builder
	events    []store.Event
	notify    chan struct{}

	// token accounting for compaction decisions
	lastPromptTokens int
	lastPromptMsgs   int
}

// ID is the session id.
func (s *Session) ID() string { return s.doc.ID }

// Workspace is the session's workspace (nil if it has none).
func (s *Session) Workspace() Workspace { return s.ws }

// Manager is the manager that owns the session.
func (s *Session) Manager() *Manager { return s.mgr }

// Info returns a copy of the session header with live counters.
func (s *Session) Info() store.Session {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.updateExtLocked()
	d := s.doc.Clone()
	d.Messages = len(s.msgs)
	return *d
}

func (s *Session) updateExtLocked() {
	if u, ok := s.ws.(ExtUpdater); ok {
		if s.doc.Ext == nil {
			s.doc.Ext = map[string]any{}
		}
		u.UpdateExt(s.doc.Ext)
	}
}

// Messages returns the full stored history.
func (s *Session) Messages() []llm.Message {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]llm.Message(nil), s.msgs...)
}

// Running reports whether the agent loop is active.
func (s *Session) Running() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.running
}

// --- events ---------------------------------------------------------------

func (s *Session) emitLocked(typ string, data map[string]any) {
	s.doc.EventSeq++
	ev := store.Event{Seq: s.doc.EventSeq, Time: time.Now().UTC(), Type: typ, Data: data}
	s.events = append(s.events, ev)
	if len(s.events) > eventRing {
		s.events = append([]store.Event(nil), s.events[len(s.events)-eventRing/2:]...)
	}
	close(s.notify)
	s.notify = make(chan struct{})
	id := s.doc.ID
	st := s.mgr.store
	s.w.do(func(ctx context.Context) error { return st.AppendEvents(ctx, id, []store.Event{ev}) })
}

// Emit adds an event to the session's log (for workspace operations such
// as a commit).
func (s *Session) Emit(typ string, data map[string]any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.emitLocked(typ, data)
}

// EventsResult is a page of events plus the reply being streamed now.
type EventsResult struct {
	Events    []store.Event `json:"events"`
	Partial   string        `json:"partial,omitempty"`
	Reasoning string        `json:"reasoning,omitempty"`
	Status    string        `json:"status"`
	LastSeq   int64         `json:"last_seq"`
}

// Events returns events after seq. When there are none and wait > 0, it
// waits up to wait for one (or for new streamed text), so clients can
// long-poll.
func (s *Session) Events(ctx context.Context, after int64, limit int, wait time.Duration) (*EventsResult, error) {
	if limit <= 0 {
		limit = 500
	}
	deadline := time.Now().Add(wait)
	for {
		s.mu.Lock()
		partialLen := s.partial.Len() + s.reasoning.Len()
		var oldest int64 = s.doc.EventSeq + 1
		if len(s.events) > 0 {
			oldest = s.events[0].Seq
		}
		if after+1 < oldest && after < s.doc.EventSeq {
			// Older than the in-memory ring: read from storage.
			s.mu.Unlock()
			evs, err := s.mgr.store.ReadEvents(ctx, s.doc.ID, after, limit)
			if err != nil {
				return nil, err
			}
			s.mu.Lock()
			res := &EventsResult{Events: evs, Status: s.doc.Status, LastSeq: s.doc.EventSeq}
			s.mu.Unlock()
			return res, nil
		}
		var out []store.Event
		for _, e := range s.events {
			if e.Seq > after {
				out = append(out, e)
				if len(out) >= limit {
					break
				}
			}
		}
		res := &EventsResult{Events: out, Partial: s.partial.String(), Reasoning: s.reasoning.String(), Status: s.doc.Status, LastSeq: s.doc.EventSeq}
		notify := s.notify
		s.mu.Unlock()
		remaining := time.Until(deadline)
		if len(out) > 0 || remaining <= 0 {
			return res, nil
		}
		select {
		case <-notify:
		case <-time.After(min(remaining, 250*time.Millisecond)):
			s.mu.Lock()
			changed := s.partial.Len()+s.reasoning.Len() != partialLen
			s.mu.Unlock()
			if changed {
				s.mu.Lock()
				res.Partial, res.Reasoning = s.partial.String(), s.reasoning.String()
				s.mu.Unlock()
				return res, nil
			}
		case <-ctx.Done():
			return res, nil
		}
	}
}

// --- persistence ----------------------------------------------------------

// checkpointLocked queues new messages, workspace changes, and the header.
func (s *Session) checkpointLocked() {
	st := s.mgr.store
	id := s.doc.ID
	if n := len(s.msgs); n > s.persisted {
		start := s.persisted
		msgs := append([]llm.Message(nil), s.msgs[start:]...)
		s.persisted = n
		s.w.do(func(ctx context.Context) error { return st.AppendMessages(ctx, id, start, msgs) })
	}
	if c, ok := s.ws.(Checkpointer); ok {
		for _, fn := range c.Checkpoint() {
			s.w.do(fn)
		}
	}
	s.updateExtLocked()
	s.doc.Updated = time.Now().UTC()
	s.doc.Messages = len(s.msgs)
	doc := s.doc.Clone()
	s.w.do(func(ctx context.Context) error { return st.PutSession(ctx, doc) })
}

// Checkpoint queues everything changed since the last checkpoint for
// storage (call it after changing workspace state outside a run).
func (s *Session) Checkpoint() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.checkpointLocked()
}

// Persist queues fn on the session's background writer, after everything
// queued before it.
func (s *Session) Persist(fn func(context.Context) error) { s.w.do(fn) }

// Flush waits until everything is stored.
func (s *Session) Flush(ctx context.Context) error {
	s.Checkpoint()
	return s.w.flush(ctx)
}

// --- user-facing operations ---------------------------------------------

// ErrBusy is returned when an operation needs the agent to be idle.
var ErrBusy = errors.New("session is running")

// Send adds a user message and runs the agent. If the agent is already
// running, the message is queued and delivered at the next step.
func (s *Session) Send(text string) error {
	text = strings.TrimSpace(text)
	if text == "" {
		return errors.New("empty message")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.doc.Title == "" {
		// A placeholder until the model names the conversation.
		s.doc.Title = placeholderTitle(text)
	}
	if s.running {
		s.pending = append(s.pending, text)
		s.emitLocked(EvStatus, map[string]any{"queued": text})
		return nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.running = true
	s.cancel = cancel
	s.runDone = make(chan struct{})
	s.pending = append(s.pending, text)
	s.setStatusLocked(StatusRunning, "")
	go s.run(ctx)
	return nil
}

// Wait blocks until the current run finishes.
func (s *Session) Wait(ctx context.Context) error {
	s.mu.Lock()
	done := s.runDone
	s.mu.Unlock()
	if done == nil {
		return nil
	}
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Ask sends text, waits for the run to finish, and returns the last
// assistant text of the run.
func (s *Session) Ask(ctx context.Context, text string) (string, error) {
	before := len(s.Messages())
	if err := s.Send(text); err != nil {
		return "", err
	}
	if err := s.Wait(ctx); err != nil {
		return "", err
	}
	msgs := s.Messages()
	for i := len(msgs) - 1; i >= before; i-- {
		if msgs[i].Role == llm.RoleAssistant && msgs[i].Content != "" {
			return msgs[i].Content, nil
		}
	}
	return "", nil
}

// Cancel stops the current run.
func (s *Session) Cancel() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pending = nil
	if s.cancel != nil {
		s.cancel()
	}
}

// SetModel switches the model for subsequent turns.
func (s *Session) SetModel(name string) error {
	cfg := s.mgr.Config()
	m, err := cfg.ResolveModel(name)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.model = m
	s.doc.Model = m.Name
	s.lastPromptTokens, s.lastPromptMsgs = 0, 0
	s.checkpointLocked()
	return nil
}

func (s *Session) setStatusLocked(status, errMsg string) {
	s.doc.Status = status
	s.doc.Error = errMsg
	data := map[string]any{"status": status}
	if errMsg != "" {
		data["error"] = errMsg
	}
	s.emitLocked(EvStatus, data)
}

// --- the agent loop -------------------------------------------------------

func (s *Session) run(ctx context.Context) {
	cfg := s.mgr.Config()
	finalStatus, finalErr := StatusIdle, ""
	defer func() {
		if r := recover(); r != nil {
			finalStatus, finalErr = StatusError, fmt.Sprintf("panic: %v", r)
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		s.partial.Reset()
		s.reasoning.Reset()
		if finalStatus == StatusIdle && len(s.pending) > 0 && ctx.Err() == nil {
			// A message was queued as the loop was finishing: keep going.
			go s.run(ctx)
			return
		}
		s.running = false
		s.cancel = nil
		s.setStatusLocked(finalStatus, finalErr)
		s.checkpointLocked()
		close(s.runDone)
		if finalStatus == StatusIdle {
			s.startAutoTitleLocked(&cfg, false)
		}
	}()

	var lastSigs []string
	steps := 0
	for {
		// Deliver queued user messages.
		s.mu.Lock()
		pending := s.pending
		s.pending = nil
		for _, t := range pending {
			s.msgs = append(s.msgs, llm.Message{Role: llm.RoleUser, Content: t})
			s.emitLocked(EvUser, map[string]any{"text": t})
		}
		if len(pending) > 0 {
			s.checkpointLocked()
		}
		model := s.model
		s.mu.Unlock()

		if steps >= cfg.MaxSteps {
			s.Emit(EvError, map[string]any{"error": fmt.Sprintf("stopped after %d steps", steps)})
			return
		}
		steps++

		if err := s.maybeCompact(ctx, &cfg, model); err != nil {
			if ctx.Err() != nil {
				finalStatus = StatusCancelled
				return
			}
			s.Emit(EvError, map[string]any{"error": "compaction failed: " + err.Error()})
		}

		req := s.buildRequest(&cfg, model)
		resp, err := model.Client.Chat(ctx, req, s.onDelta)
		s.mu.Lock()
		s.partial.Reset()
		s.reasoning.Reset()
		s.mu.Unlock()
		if err != nil {
			if ctx.Err() != nil {
				finalStatus = StatusCancelled
				return
			}
			finalStatus, finalErr = StatusError, err.Error()
			s.Emit(EvError, map[string]any{"error": err.Error()})
			return
		}

		msg := resp.Message
		msg.Role = llm.RoleAssistant
		s.mu.Lock()
		s.doc.Usage.Add(resp.Usage)
		if resp.Usage.PromptTokens > 0 {
			s.lastPromptTokens = resp.Usage.PromptTokens + resp.Usage.CompletionTokens
			s.lastPromptMsgs = len(s.msgs) + 1
		}
		s.msgs = append(s.msgs, msg)
		data := map[string]any{"text": msg.Content, "usage": resp.Usage, "finish": resp.FinishReason}
		if msg.Reasoning != "" {
			data["reasoning"] = msg.Reasoning
		}
		s.emitLocked(EvAssistant, data)
		s.checkpointLocked()
		hasPending := len(s.pending) > 0
		s.mu.Unlock()

		if len(msg.ToolCalls) == 0 {
			if hasPending {
				continue
			}
			if strings.TrimSpace(msg.Content) == "" {
				if resp.FinishReason == "length" {
					s.Emit(EvError, map[string]any{"error": "reply hit max_tokens before any output"})
				} else {
					s.Emit(EvError, map[string]any{"error": "the model ended its turn without an answer or a tool call; if it meant to call a tool, the server's tool-call parser may not match the model"})
				}
			}
			return
		}

		results := s.runTools(ctx, &cfg, msg.ToolCalls)

		// Repetition guard: small models sometimes loop on one call.
		for i, tc := range msg.ToolCalls {
			sig := tc.Name + "\x00" + tc.Args
			lastSigs = append(lastSigs, sig)
			if len(lastSigs) > 3 {
				lastSigs = lastSigs[1:]
			}
			if len(lastSigs) == 3 && lastSigs[0] == sig && lastSigs[1] == sig {
				results[i].Content += "\n\nNote: you have made this exact call 3 times in a row. Stop repeating it and try a different approach."
			}
		}

		s.mu.Lock()
		s.msgs = append(s.msgs, results...)
		s.checkpointLocked()
		s.mu.Unlock()
		if ctx.Err() != nil {
			finalStatus = StatusCancelled
			return
		}
	}
}

func (s *Session) onDelta(d llm.Delta) {
	s.mu.Lock()
	s.partial.WriteString(d.Text)
	s.reasoning.WriteString(d.Reasoning)
	// Wake long-pollers without creating an event per token.
	close(s.notify)
	s.notify = make(chan struct{})
	s.mu.Unlock()
}

// contextMessages is what the model sees: the compaction summary (if any)
// followed by the messages since.
func (s *Session) contextMessagesLocked() []llm.Message {
	start := s.doc.CompactedThrough
	if start > len(s.msgs) {
		start = len(s.msgs)
	}
	msgs := make([]llm.Message, 0, len(s.msgs)-start+1)
	if s.doc.Summary != "" {
		sum := "[Summary of the earlier conversation]\n" + s.doc.Summary
		if start < len(s.msgs) && s.msgs[start].Role == llm.RoleUser {
			first := s.msgs[start]
			first.Content = sum + "\n\n[Next message]\n" + first.Content
			msgs = append(msgs, first)
			start++
		} else {
			msgs = append(msgs, llm.Message{Role: llm.RoleUser, Content: sum})
		}
	}
	return append(msgs, s.msgs[start:]...)
}

func (s *Session) buildRequest(cfg *Config, model *Model) *llm.Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	var defs []llm.Tool
	if len(s.tools) > 0 {
		defs = make([]llm.Tool, len(s.tools))
		for i, t := range s.tools {
			defs[i] = t.Def
		}
	}
	return &llm.Request{
		Model:         model.Config.Model,
		System:        cfg.systemPrompt(s.doc.Instructions),
		Messages:      s.contextMessagesLocked(),
		Tools:         defs,
		MaxTokens:     model.Config.MaxTokens,
		Temperature:   model.Config.Temperature,
		ContextWindow: model.Config.ContextWindow,
	}
}

// estimateTokens is a cheap token estimate (~3.5 chars per token).
func estimateTokens(msgs []llm.Message) int {
	n := 0
	for _, m := range msgs {
		n += len(m.Content) + len(m.Reasoning)/4 + 16
		for _, tc := range m.ToolCalls {
			n += len(tc.Name) + len(tc.Args) + 16
		}
	}
	return n * 2 / 7
}

func (s *Session) promptEstimateLocked(cfg *Config) int {
	if s.lastPromptTokens > 0 && s.lastPromptMsgs <= len(s.msgs) && s.lastPromptMsgs > s.doc.CompactedThrough {
		return s.lastPromptTokens + estimateTokens(s.msgs[s.lastPromptMsgs:])
	}
	sys := cfg.systemPrompt(s.doc.Instructions)
	toolChars := 0
	for _, t := range s.tools {
		b, _ := json.Marshal(t.Def)
		toolChars += len(b)
	}
	return estimateTokens(s.contextMessagesLocked()) + (len(sys)+toolChars)*2/7
}

// ContextInfo is how full the session's context window is.
type ContextInfo struct {
	// Tokens is the estimated prompt size of the next model call.
	Tokens int `json:"tokens"`
	// Window is the model's context window; Budget leaves room for the
	// reply (Window - MaxTokens). Compaction starts at 85% of Budget.
	Window int `json:"window"`
	Budget int `json:"budget"`
	// CompactAt is the token count that triggers compaction.
	CompactAt        int `json:"compact_at"`
	CompactedThrough int `json:"compacted_through"`
	Messages         int `json:"messages"`
}

// Context reports the session's context-window usage.
func (s *Session) Context() ContextInfo {
	cfg := s.mgr.Config()
	s.mu.Lock()
	defer s.mu.Unlock()
	mc := s.model.Config
	budget := mc.ContextWindow - mc.MaxTokens
	return ContextInfo{
		Tokens:           s.promptEstimateLocked(&cfg),
		Window:           mc.ContextWindow,
		Budget:           budget,
		CompactAt:        budget * 85 / 100,
		CompactedThrough: s.doc.CompactedThrough,
		Messages:         len(s.msgs),
	}
}

// maybeCompact summarizes older history when the context nears the model's
// window. Compaction is the only thing that rewrites the prompt prefix, so
// it is done rarely and in one big step rather than trimming every turn.
func (s *Session) maybeCompact(ctx context.Context, cfg *Config, model *Model) error {
	s.mu.Lock()
	budget := model.Config.ContextWindow - model.Config.MaxTokens
	est := s.promptEstimateLocked(cfg)
	if budget <= 0 || est < budget*85/100 {
		s.mu.Unlock()
		return nil
	}
	// Choose the earliest cut that leaves the kept tail under half the
	// budget. A cut may not land on a tool result (it must follow its call).
	cut := -1
	for i := s.doc.CompactedThrough + 1; i < len(s.msgs); i++ {
		if s.msgs[i].Role == llm.RoleTool {
			continue
		}
		if estimateTokens(s.msgs[i:]) < budget/2 {
			cut = i
			break
		}
	}
	if cut < 0 {
		// One enormous turn: cut right before the latest assistant message.
		for i := len(s.msgs) - 1; i > s.doc.CompactedThrough; i-- {
			if s.msgs[i].Role != llm.RoleTool {
				cut = i
				break
			}
		}
	}
	if cut <= s.doc.CompactedThrough {
		s.mu.Unlock()
		return nil
	}
	transcript := renderTranscript(s.doc.Summary, s.msgs[s.doc.CompactedThrough:cut], budget*3)
	s.mu.Unlock()

	s.Emit(EvCompact, map[string]any{"status": "start", "estimated_tokens": est})
	resp, err := model.Client.Chat(ctx, &llm.Request{
		Model:         model.Config.Model,
		System:        cfg.CompactSystem,
		Messages:      []llm.Message{{Role: llm.RoleUser, Content: transcript + "\n\n" + cfg.CompactPrompt}},
		MaxTokens:     model.Config.MaxTokens,
		ContextWindow: model.Config.ContextWindow,
	}, nil)
	if err != nil {
		return err
	}
	summary := strings.TrimSpace(resp.Message.Content)
	switch {
	case summary == "":
		// e.g. a thinking model spent the whole reply budget reasoning.
		// Committing it would drop everything before the cut.
		s.Emit(EvCompact, map[string]any{"status": "failed"})
		return fmt.Errorf("the summary came back empty (finish reason %q); history kept as is", resp.FinishReason)
	case resp.FinishReason == "length":
		s.Emit(EvCompact, map[string]any{"status": "failed"})
		return errors.New("the summary was cut off at max_tokens; history kept as is")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.doc.Usage.Add(resp.Usage)
	s.doc.Summary = summary
	s.doc.CompactedThrough = cut
	s.lastPromptTokens, s.lastPromptMsgs = 0, 0
	s.emitLocked(EvCompact, map[string]any{"status": "done", "compacted_through": cut})
	s.checkpointLocked()
	return nil
}

// renderTranscript flattens messages to text for summarization, clipping
// tool output and keeping at most maxChars (dropping the oldest).
func renderTranscript(prevSummary string, msgs []llm.Message, maxChars int) string {
	var parts []string
	for _, m := range msgs {
		switch m.Role {
		case llm.RoleTool:
			parts = append(parts, fmt.Sprintf("[tool %s result]\n%s", m.Name, Clip(m.Content, 2000)))
		case llm.RoleAssistant:
			p := "[assistant]\n" + m.Content
			for _, tc := range m.ToolCalls {
				p += fmt.Sprintf("\n(call %s %s)", tc.Name, Clip(tc.Args, 1000))
			}
			parts = append(parts, p)
		default:
			parts = append(parts, "[user]\n"+m.Content)
		}
	}
	total := 0
	start := len(parts)
	for start > 0 && total+len(parts[start-1]) < maxChars {
		start--
		total += len(parts[start])
	}
	out := strings.Join(parts[start:], "\n\n")
	if prevSummary != "" {
		out = "[Summary of even earlier conversation]\n" + prevSummary + "\n\n" + out
	}
	return "Conversation to summarize:\n\n" + out
}

// runTools executes calls, running adjacent read-only calls concurrently,
// and returns one tool message per call in order.
func (s *Session) runTools(ctx context.Context, cfg *Config, calls []llm.ToolCall) []llm.Message {
	s.mu.Lock()
	byName := map[string]*Tool{}
	for _, t := range s.tools {
		byName[t.Def.Name] = t
	}
	for _, tc := range calls {
		s.emitLocked(EvToolCall, map[string]any{"id": tc.ID, "name": tc.Name, "args": tc.Args})
	}
	s.mu.Unlock()

	alias := func(name, args string) (string, string, bool) {
		if cfg.AliasTool == nil {
			return "", "", false
		}
		return cfg.AliasTool(name, args)
	}

	out := make([]llm.Message, len(calls))
	runOne := func(i int) {
		tc := calls[i]
		var content string
		t := byName[tc.Name]
		args := tc.Args
		if t == nil {
			if name, a, ok := alias(tc.Name, tc.Args); ok {
				t, args = byName[name], a
			}
		}
		start := time.Now()
		isErr := false
		switch {
		case ctx.Err() != nil:
			content, isErr = "cancelled by user", true
		case t == nil:
			names := make([]string, 0, len(byName))
			for _, t := range s.tools {
				names = append(names, t.Def.Name)
			}
			content, isErr = fmt.Sprintf("Error: unknown tool %q. Available tools: %s", tc.Name, strings.Join(names, ", ")), true
		default:
			res, err := t.Run(ctx, args)
			if err != nil {
				content, isErr = "Error: "+err.Error(), true
			} else {
				content = res
			}
		}
		content = TruncateMiddle(content, cfg.MaxToolOutput)
		out[i] = llm.Message{Role: llm.RoleTool, ToolCallID: tc.ID, Name: tc.Name, Content: content}
		s.Emit(EvToolResult, map[string]any{
			"id": tc.ID, "name": tc.Name, "error": isErr,
			"output": Clip(content, 4000), "ms": time.Since(start).Milliseconds(),
		})
	}
	lookup := func(c llm.ToolCall) *Tool {
		if t := byName[c.Name]; t != nil {
			return t
		}
		if name, _, ok := alias(c.Name, c.Args); ok {
			return byName[name]
		}
		return nil
	}
	for i := 0; i < len(calls); {
		t := lookup(calls[i])
		if t == nil || !t.ReadOnly {
			runOne(i)
			i++
			continue
		}
		j := i
		var wg sync.WaitGroup
		for j < len(calls) {
			if tj := lookup(calls[j]); tj == nil || !tj.ReadOnly {
				break
			}
			wg.Add(1)
			go func(k int) { defer wg.Done(); runOne(k) }(j)
			j++
		}
		wg.Wait()
		i = j
	}
	return out
}

// TruncateMiddle keeps the head and tail of s within max bytes, cutting
// only between UTF-8 characters.
func TruncateMiddle(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	head := runeStart(s, max*2/3)
	tail := runeStart(s, len(s)-(max-max*2/3))
	return s[:head] + fmt.Sprintf("\n… [%d characters omitted] …\n", tail-head) + s[tail:]
}

// Clip cuts s to at most n bytes, between UTF-8 characters, marking the cut.
func Clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:runeStart(s, max(n, 0))] + "…"
}

// runeStart moves i back to the start of the UTF-8 character it falls in.
func runeStart(s string, i int) int {
	for i > 0 && i < len(s) && !utf8.RuneStart(s[i]) {
		i--
	}
	return i
}

// close stops the run and the writer.
func (s *Session) close(ctx context.Context) error {
	s.Cancel()
	_ = s.Wait(ctx)
	err := s.Flush(ctx)
	s.w.close()
	if c, ok := s.ws.(WorkspaceCloser); ok {
		err = errors.Join(err, c.Close(ctx))
	}
	return err
}

// DeleteTurn removes one exchange from the history: the user message at
// index and everything after it up to the next user message (the replies,
// tool calls, and tool results it led to), plus their entries in the event
// log. It returns how many messages were removed. The session must be idle.
//
// If any removed message was already folded into the compaction summary,
// the summary is dropped too (it could repeat what was deleted), and the
// next turn summarizes the remaining history again if it is still too long.
func (s *Session) DeleteTurn(ctx context.Context, index int) (int, error) {
	ed, ok := s.mgr.store.(store.Editor)
	if !ok {
		return 0, errors.New("this session store cannot delete messages")
	}
	if err := s.Flush(ctx); err != nil {
		return 0, err
	}
	stored, err := s.mgr.store.ReadEvents(ctx, s.doc.ID, 0, 0)
	if err != nil {
		return 0, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.running {
		return 0, ErrBusy
	}
	if index < 0 || index >= len(s.msgs) || s.msgs[index].Role != llm.RoleUser {
		return 0, fmt.Errorf("message %d is not a user message", index)
	}
	end := index + 1
	for end < len(s.msgs) && s.msgs[end].Role != llm.RoleUser {
		end++
	}
	turn := 0 // which user message this is, counting from 0
	users := 0
	for i, m := range s.msgs {
		if m.Role == llm.RoleUser {
			if i < index {
				turn++
			}
			users++
		}
	}

	// The events for the turn run from its user event to the next one.
	// Events written since the read above are only in memory.
	evs := stored
	var last int64
	if len(evs) > 0 {
		last = evs[len(evs)-1].Seq
	}
	for _, e := range s.events {
		if e.Seq > last {
			evs = append(evs, e)
		}
	}
	var userSeqs []int64
	for _, e := range evs {
		if e.Type == EvUser {
			userSeqs = append(userSeqs, e.Seq)
		}
	}
	var drop []int64
	if len(userSeqs) == users { // otherwise the log doesn't line up; leave it
		from, to := userSeqs[turn], int64(1<<62)
		if turn+1 < len(userSeqs) {
			to = userSeqs[turn+1]
		}
		for _, e := range evs {
			if e.Seq >= from && e.Seq < to && e.Type != EvStatus && e.Type != EvCompact {
				drop = append(drop, e.Seq)
			}
		}
	}

	removed := end - index
	s.msgs = append(s.msgs[:index:index], s.msgs[end:]...)
	if index < s.doc.CompactedThrough {
		s.doc.Summary = ""
		s.doc.CompactedThrough = 0
	}
	s.lastPromptTokens, s.lastPromptMsgs = 0, 0
	s.events = slices.DeleteFunc(s.events, func(e store.Event) bool { return slices.Contains(drop, e.Seq) })

	id, st := s.doc.ID, s.mgr.store
	tail := append([]llm.Message(nil), s.msgs[index:]...)
	n := len(s.msgs)
	s.persisted = n
	s.w.do(func(ctx context.Context) error { return st.AppendMessages(ctx, id, index, tail) })
	s.w.do(func(ctx context.Context) error { return ed.TruncateMessages(ctx, id, n) })
	s.w.do(func(ctx context.Context) error { return ed.DeleteEvents(ctx, id, drop) })
	s.emitLocked(EvDeleted, map[string]any{"index": index, "count": removed})
	s.checkpointLocked()
	return removed, nil
}
