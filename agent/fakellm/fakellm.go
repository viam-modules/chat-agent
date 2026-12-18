// Package fakellm is a scripted OpenAI-compatible chat server for tests.
package fakellm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
)

// Request is the subset of a chat request the script sees.
type Request struct {
	Model    string           `json:"model"`
	Messages []map[string]any `json:"messages"`
	Tools    []map[string]any `json:"tools"`
	Extra    map[string]any   `json:"-"`
}

// Call is one tool call to return.
type Call struct {
	Name string
	Args any
}

// Reply is what the fake model answers.
type Reply struct {
	Text  string
	Calls []Call
	// PromptTokens to report in usage.
	PromptTokens int
}

// Server serves replies from Script.
type Server struct {
	*httptest.Server
	mu       sync.Mutex
	Requests []map[string]any
	Script   func(n int, req Request) Reply
	// Models is what GET /v1/models lists, as vLLM does (default: one
	// model "fake" with a 32768-token window).
	Models []map[string]any
}

// New starts a server.
func New(script func(n int, req Request) Reply) *Server {
	s := &Server{Script: script}
	s.Server = httptest.NewServer(http.HandlerFunc(s.handle))
	return s
}

// URL is the base URL to configure (".../v1").
func (s *Server) URL() string { return s.Server.URL + "/v1" }

// Count is the number of requests served.
func (s *Server) Count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.Requests)
}

func (s *Server) handle(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/models") {
		s.mu.Lock()
		models := s.Models
		s.mu.Unlock()
		if models == nil {
			models = []map[string]any{{"id": "fake", "object": "model", "max_model_len": 32768}}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": models})
		return
	}
	var raw map[string]any
	if err := json.NewDecoder(r.Body).Decode(&raw); err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	s.mu.Lock()
	n := len(s.Requests)
	s.Requests = append(s.Requests, raw)
	s.mu.Unlock()
	b, _ := json.Marshal(raw)
	var req Request
	_ = json.Unmarshal(b, &req)
	req.Extra = raw
	rep := s.Script(n, req)

	w.Header().Set("Content-Type", "text/event-stream")
	fl := w.(http.Flusher)
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		fl.Flush()
	}
	fmt.Fprint(w, ": keepalive\n\n")
	// Stream text in two pieces to exercise delta handling.
	if rep.Text != "" {
		h := len(rep.Text) / 2
		for _, part := range []string{rep.Text[:h], rep.Text[h:]} {
			send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": part}}}})
		}
	}
	for i, c := range rep.Calls {
		args, _ := json.Marshal(c.Args)
		a := string(args)
		h := len(a) / 2
		send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": i, "id": fmt.Sprintf("tc_%d_%d", n, i), "type": "function", "function": map[string]any{"name": c.Name, "arguments": a[:h]}},
		}}}}})
		send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
			map[string]any{"index": i, "function": map[string]any{"arguments": a[h:]}},
		}}}}})
	}
	finish := "stop"
	if len(rep.Calls) > 0 {
		finish = "tool_calls"
	}
	pt := rep.PromptTokens
	if pt == 0 {
		pt = 100
	}
	send(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{}, "finish_reason": finish}},
		"usage": map[string]any{"prompt_tokens": pt, "completion_tokens": 10, "cost": 0.001, "prompt_tokens_details": map[string]any{"cached_tokens": 50}}})
	fmt.Fprint(w, "data: [DONE]\n\n")
	fl.Flush()
}

// LastUser returns the content of the last user or tool message.
func LastContent(req Request) string {
	if len(req.Messages) == 0 {
		return ""
	}
	m := req.Messages[len(req.Messages)-1]
	switch c := m["content"].(type) {
	case string:
		return c
	case []any:
		if len(c) > 0 {
			if p, ok := c[0].(map[string]any); ok {
				s, _ := p["text"].(string)
				return s
			}
		}
	}
	return ""
}
