// Package store persists agent state: session headers, the full message
// history, and an event log for UIs. Mongo is the production backend; Mem is
// for tests and throwaway runs.
//
// Agents that keep more state than a conversation (a coding agent's files,
// for example) extend Store with their own methods and keep extra header
// fields in Session.Ext.
package store

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"time"

	"go.mongodb.org/mongo-driver/v2/bson"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// ErrNotFound is returned for an unknown session.
var ErrNotFound = errors.New("session not found")

// Session is the persisted header of a session.
type Session struct {
	ID    string `json:"id" bson:"_id"`
	Title string `json:"title,omitempty" bson:"title,omitempty"`
	// TitleSource says where Title came from: TitleUser (set by the user;
	// never replaced automatically), TitleAuto (written by the model), or
	// empty (a placeholder, such as the start of the first message).
	TitleSource string `json:"title_source,omitempty" bson:"title_source,omitempty"`
	// TitleTurns is how many user messages the conversation had when the
	// model last titled it.
	TitleTurns int       `json:"title_turns,omitempty" bson:"title_turns,omitempty"`
	Owner      string    `json:"owner,omitempty" bson:"owner,omitempty"`
	Model      string    `json:"model" bson:"model"`
	Status     string    `json:"status" bson:"status"`
	Error      string    `json:"error,omitempty" bson:"error,omitempty"`
	Created    time.Time `json:"created" bson:"created"`
	Updated    time.Time `json:"updated" bson:"updated"`
	Usage      llm.Usage `json:"usage" bson:"usage"`
	Messages   int       `json:"messages" bson:"messages"`
	// Context compaction: messages [0, CompactedThrough) are replaced in
	// the model's context by Summary. The full history stays stored.
	CompactedThrough int    `json:"compacted_through,omitempty" bson:"compacted_through,omitempty"`
	Summary          string `json:"summary,omitempty" bson:"summary,omitempty"`
	// Instructions is session context computed once at creation (for a
	// coding agent: a file overview and AGENTS.md). It is part of the system
	// prompt and kept fixed so the prompt prefix stays cacheable.
	Instructions string `json:"-" bson:"instructions,omitempty"`
	// EventSeq is the last event sequence number written.
	EventSeq int64 `json:"event_seq" bson:"event_seq"`
	// Ext holds header fields added by the agent built on this package
	// (e.g. a coding agent's repo and file counts). They are stored and
	// serialized at the top level, next to the fields above.
	Ext map[string]any `json:"-" bson:",inline"`
}

// Clone returns a copy that shares nothing mutable at the top level.
func (s *Session) Clone() *Session {
	cp := *s
	cp.Ext = maps.Clone(s.Ext)
	return &cp
}

type sessionJSON Session

// MarshalJSON writes Ext's keys beside the regular fields.
func (s Session) MarshalJSON() ([]byte, error) {
	b, err := json.Marshal(sessionJSON(s))
	if err != nil || len(s.Ext) == 0 {
		return b, err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	for k, v := range s.Ext {
		if _, taken := m[k]; !taken {
			m[k] = v
		}
	}
	return json.Marshal(m)
}

// UnmarshalJSON reads unknown keys into Ext.
func (s *Session) UnmarshalJSON(b []byte) error {
	var core sessionJSON
	if err := json.Unmarshal(b, &core); err != nil {
		return err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return err
	}
	for _, k := range knownJSONKeys {
		delete(m, k)
	}
	core.Ext = nil
	if len(m) > 0 {
		core.Ext = m
	}
	*s = Session(core)
	return nil
}

var knownJSONKeys = []string{
	"id", "title", "title_source", "title_turns", "owner", "model", "status", "error", "created", "updated", "usage",
	"messages", "compacted_through", "summary", "event_seq",
}

// DecodeExt decodes Ext[key] into v, whatever form the backend returned
// it in (a Go value, a JSON-decoded map, or a BSON document).
func (s Session) DecodeExt(key string, v any) (bool, error) {
	raw, ok := s.Ext[key]
	if !ok || raw == nil {
		return false, nil
	}
	b, err := bson.Marshal(bson.D{{Key: "v", Value: raw}})
	if err != nil {
		return true, err
	}
	return true, bson.Raw(b).Lookup("v").Unmarshal(v)
}

// Title sources (Session.TitleSource).
const (
	TitleUser = "user"
	TitleAuto = "auto"
)

// Event is one entry of a session's UI-facing log.
type Event struct {
	Seq  int64          `json:"seq" bson:"seq"`
	Time time.Time      `json:"time" bson:"time"`
	Type string         `json:"type" bson:"type"`
	Data map[string]any `json:"data,omitempty" bson:"data,omitempty"`
}

// ListFilter narrows ListSessions.
type ListFilter struct {
	Owner string
	Limit int
}

// Store is the persistence backend.
type Store interface {
	PutSession(ctx context.Context, s *Session) error
	GetSession(ctx context.Context, id string) (*Session, error)
	ListSessions(ctx context.Context, f ListFilter) ([]*Session, error)
	// DeleteSession removes the session and everything stored for it.
	DeleteSession(ctx context.Context, id string) error

	// AppendMessages stores msgs as history entries start, start+1, ...
	// (idempotent: re-writing an index replaces it).
	AppendMessages(ctx context.Context, id string, start int, msgs []llm.Message) error
	LoadMessages(ctx context.Context, id string) ([]llm.Message, error)

	AppendEvents(ctx context.Context, id string, evs []Event) error
	ReadEvents(ctx context.Context, id string, after int64, limit int) ([]Event, error)

	Close(ctx context.Context) error
}

// Editor is implemented by stores that can remove history, for deleting
// messages from a session. Both Mongo and Mem implement it.
type Editor interface {
	// TruncateMessages removes history entries n, n+1, ...
	TruncateMessages(ctx context.Context, id string, n int) error
	// DeleteEvents removes the events with these sequence numbers.
	DeleteEvents(ctx context.Context, id string, seqs []int64) error
}
