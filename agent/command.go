package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/viam-modules/chat-agent/agent/store"
)

// Commands implements the session verbs every agent component exposes
// through DoCommand, so a Viam component (or any other front end) gets the
// same API: create_session, send, ask, events, cancel, get_session,
// list_sessions, delete_session, delete_turn, unload_session, set_model,
// set_title, models.
type Commands struct {
	Mgr *Manager
	// Create makes a session from create_session's arguments. Default:
	// title, owner, model, and instructions from the command.
	Create func(ctx context.Context, cmd map[string]any) (*Session, error)
	// Extra adds fields to the results of ask and get_session (e.g. a coding
	// agent's changed files).
	Extra func(s *Session) map[string]any
	// More are extra entries for the models verb's result.
	More func() map[string]any
}

// CommandVerbs lists the verbs Commands handles.
var CommandVerbs = []string{
	"create_session", "send", "ask", "events", "cancel", "get_session", "list_sessions",
	"delete_session", "delete_turn", "unload_session", "set_model", "set_title", "models",
}

// ToMap converts a value to the plain map form DoCommand returns.
func ToMap(v any) (map[string]any, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Args decodes a command map into a struct via JSON.
func Args(cmd map[string]any, v any) error {
	b, err := json.Marshal(cmd)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

// SessionFromCommand loads the session named by cmd["session_id"].
func (c *Commands) SessionFromCommand(ctx context.Context, cmd map[string]any) (*Session, error) {
	id, _ := cmd["session_id"].(string)
	if id == "" {
		return nil, errors.New("session_id is required")
	}
	return c.Mgr.Get(ctx, id)
}

// Do runs cmd if it is one of CommandVerbs. handled is false for any other
// verb, so the caller can dispatch its own.
func (c *Commands) Do(ctx context.Context, cmd map[string]any) (out map[string]any, handled bool, err error) {
	verb, _ := cmd["command"].(string)
	switch verb {
	case "create_session":
		var s *Session
		if c.Create != nil {
			s, err = c.Create(ctx, cmd)
		} else {
			var o CreateOptions
			if err := Args(cmd, &o); err != nil {
				return nil, true, err
			}
			s, err = c.Mgr.Create(ctx, o)
		}
		if err != nil {
			return nil, true, err
		}
		out, err = ToMap(map[string]any{"session": s.Info()})
		return out, true, err

	case "send":
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		text, _ := cmd["text"].(string)
		if err := s.Send(text); err != nil {
			return nil, true, err
		}
		return map[string]any{"ok": true, "session_id": s.ID()}, true, nil

	case "ask":
		// Send and wait for the run to finish (up to wait_ms, default 10
		// min); returns the final assistant text. Convenient for scripts.
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		text, _ := cmd["text"].(string)
		wait := 10 * time.Minute
		if ms, ok := cmd["wait_ms"].(float64); ok && ms > 0 {
			wait = time.Duration(ms) * time.Millisecond
		}
		wctx, cancel := context.WithTimeout(ctx, wait)
		defer cancel()
		reply, err := s.Ask(wctx, text)
		if err != nil {
			if wctx.Err() != nil {
				return map[string]any{"done": false, "session_id": s.ID()}, true, nil
			}
			return nil, true, err
		}
		info := s.Info()
		res := map[string]any{"done": true, "reply": reply, "status": info.Status, "error": info.Error, "usage": info.Usage, "context": s.Context()}
		c.addExtra(s, res)
		out, err = ToMap(res)
		return out, true, err

	case "events":
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		var a struct {
			After  int64 `json:"after"`
			Limit  int   `json:"limit"`
			WaitMS int   `json:"wait_ms"`
		}
		if err := Args(cmd, &a); err != nil {
			return nil, true, err
		}
		wait := min(time.Duration(a.WaitMS)*time.Millisecond, 30*time.Second)
		res, err := s.Events(ctx, a.After, a.Limit, wait)
		if err != nil {
			return nil, true, err
		}
		out, err = ToMap(res)
		return out, true, err

	case "cancel":
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		s.Cancel()
		return map[string]any{"ok": true}, true, nil

	case "get_session":
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		res := map[string]any{"session": s.Info(), "context": s.Context()}
		c.addExtra(s, res)
		if b, _ := cmd["messages"].(bool); b {
			res["messages"] = s.Messages()
		}
		out, err = ToMap(res)
		return out, true, err

	case "list_sessions":
		var f struct {
			Owner string `json:"owner"`
			Limit int    `json:"limit"`
		}
		if err := Args(cmd, &f); err != nil {
			return nil, true, err
		}
		if f.Limit == 0 {
			f.Limit = 100
		}
		list, err := c.Mgr.List(ctx, store.ListFilter{Owner: f.Owner, Limit: f.Limit})
		if err != nil {
			return nil, true, err
		}
		out, err = ToMap(map[string]any{"sessions": list})
		return out, true, err

	case "delete_session":
		id, _ := cmd["session_id"].(string)
		if id == "" {
			return nil, true, errors.New("session_id is required")
		}
		return map[string]any{"ok": true}, true, c.Mgr.Delete(ctx, id)

	case "delete_turn":
		// Deletes the user message at index (an index into get_session's
		// messages) and the replies and tool calls that followed it.
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		var a struct {
			Index *int `json:"index"`
		}
		if err := Args(cmd, &a); err != nil {
			return nil, true, err
		}
		if a.Index == nil {
			return nil, true, errors.New("index is required")
		}
		n, err := s.DeleteTurn(ctx, *a.Index)
		if err == nil {
			err = s.Flush(ctx)
		}
		if err != nil {
			return nil, true, err
		}
		return map[string]any{"ok": true, "removed": n}, true, nil

	case "unload_session":
		id, _ := cmd["session_id"].(string)
		if id == "" {
			return nil, true, errors.New("session_id is required")
		}
		return map[string]any{"ok": true}, true, c.Mgr.Unload(ctx, id)

	case "set_model":
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		m, _ := cmd["model"].(string)
		return map[string]any{"ok": true, "model": m}, true, s.SetModel(m)

	case "set_title":
		// A title names the session for good: automatic titling never
		// replaces it. An empty title hands naming back to the model.
		s, err := c.SessionFromCommand(ctx, cmd)
		if err != nil {
			return nil, true, err
		}
		var a struct {
			Title string `json:"title"`
		}
		if err := Args(cmd, &a); err != nil {
			return nil, true, err
		}
		s.SetTitle(a.Title)
		if err := s.Flush(ctx); err != nil {
			return nil, true, err
		}
		out, err = ToMap(map[string]any{"ok": true, "session": s.Info()})
		return out, true, err

	case "models":
		cfg := c.Mgr.Config()
		names := make([]string, 0, len(cfg.Models))
		for n := range cfg.Models {
			names = append(names, n)
		}
		sort.Strings(names)
		res := map[string]any{"models": names, "default": cfg.DefaultModel, "openrouter": cfg.OpenRouterAPIKey != ""}
		if c.More != nil {
			for k, v := range c.More() {
				res[k] = v
			}
		}
		out, err = ToMap(res)
		return out, true, err
	}
	return nil, false, nil
}

func (c *Commands) addExtra(s *Session, res map[string]any) {
	if c.Extra == nil {
		return
	}
	for k, v := range c.Extra(s) {
		res[k] = v
	}
}

// UnknownCommand is the error for a verb nobody handled.
func UnknownCommand(verb string, known []string) error {
	return fmt.Errorf("unknown command %q (known: %v)", verb, known)
}
