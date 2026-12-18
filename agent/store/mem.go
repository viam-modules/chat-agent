package store

import (
	"context"
	"slices"
	"sort"
	"sync"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// Mem is an in-process Store.
type Mem struct {
	mu       sync.Mutex
	sessions map[string]*Session
	msgs     map[string][]llm.Message
	events   map[string][]Event
}

// NewMem returns an empty in-memory store.
func NewMem() *Mem {
	return &Mem{
		sessions: map[string]*Session{},
		msgs:     map[string][]llm.Message{},
		events:   map[string][]Event{},
	}
}

func (m *Mem) PutSession(_ context.Context, s *Session) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sessions[s.ID] = s.Clone()
	return nil
}

func (m *Mem) GetSession(_ context.Context, id string) (*Session, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	s, ok := m.sessions[id]
	if !ok {
		return nil, ErrNotFound
	}
	return s.Clone(), nil
}

func (m *Mem) ListSessions(_ context.Context, f ListFilter) ([]*Session, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []*Session
	for _, s := range m.sessions {
		if f.Owner != "" && s.Owner != f.Owner {
			continue
		}
		out = append(out, s.Clone())
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Updated.After(out[j].Updated) })
	if f.Limit > 0 && len(out) > f.Limit {
		out = out[:f.Limit]
	}
	return out, nil
}

func (m *Mem) DeleteSession(_ context.Context, id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.sessions, id)
	delete(m.msgs, id)
	delete(m.events, id)
	return nil
}

func (m *Mem) AppendMessages(_ context.Context, id string, start int, msgs []llm.Message) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	cur := m.msgs[id]
	for i, msg := range msgs {
		idx := start + i
		for len(cur) <= idx {
			cur = append(cur, llm.Message{})
		}
		cur[idx] = msg
	}
	m.msgs[id] = cur
	return nil
}

func (m *Mem) LoadMessages(_ context.Context, id string) ([]llm.Message, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]llm.Message(nil), m.msgs[id]...), nil
}

func (m *Mem) AppendEvents(_ context.Context, id string, evs []Event) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.events[id] = append(m.events[id], evs...)
	return nil
}

func (m *Mem) ReadEvents(_ context.Context, id string, after int64, limit int) ([]Event, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []Event
	for _, e := range m.events[id] {
		if e.Seq > after {
			out = append(out, e)
			if limit > 0 && len(out) >= limit {
				break
			}
		}
	}
	return out, nil
}

// TruncateMessages implements Editor.
func (m *Mem) TruncateMessages(_ context.Context, id string, n int) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if cur := m.msgs[id]; n < len(cur) {
		m.msgs[id] = cur[:n:n]
	}
	return nil
}

// DeleteEvents implements Editor.
func (m *Mem) DeleteEvents(_ context.Context, id string, seqs []int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.events[id] = slices.DeleteFunc(slices.Clone(m.events[id]), func(e Event) bool { return slices.Contains(seqs, e.Seq) })
	return nil
}

func (m *Mem) Close(context.Context) error { return nil }
