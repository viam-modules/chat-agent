package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// Ollama is a client for Ollama's native /api/chat. It is preferred over
// Ollama's OpenAI shim because only the native API lets us set num_ctx
// (Ollama's default context is far too small for a coding agent and
// silently truncates the prompt) and keep_alive (so the model stays loaded
// between turns).
type Ollama struct {
	BaseURL   string // default http://localhost:11434
	KeepAlive string // default "30m"
	Options   map[string]any
	HTTP      *http.Client
}

type olMessage struct {
	Role      string       `json:"role"`
	Content   string       `json:"content"`
	Thinking  string       `json:"thinking,omitempty"`
	ToolCalls []olToolCall `json:"tool_calls,omitempty"`
	ToolName  string       `json:"tool_name,omitempty"`
}

type olToolCall struct {
	Function struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"function"`
}

// Chat implements Client.
func (c *Ollama) Chat(ctx context.Context, req *Request, onDelta func(Delta)) (*Response, error) {
	base := c.BaseURL
	if base == "" {
		base = "http://localhost:11434"
	}
	base = strings.TrimSuffix(strings.TrimRight(base, "/"), "/v1")
	msgs := make([]olMessage, 0, len(req.Messages)+1)
	if req.System != "" {
		msgs = append(msgs, olMessage{Role: RoleSystem, Content: req.System})
	}
	for _, m := range req.Messages {
		om := olMessage{Role: m.Role, Content: m.Content}
		if m.Role == RoleTool {
			om.ToolName = m.Name
		}
		for _, tc := range m.ToolCalls {
			var otc olToolCall
			otc.Function.Name = tc.Name
			args := strings.TrimSpace(tc.Args)
			if args == "" || !json.Valid([]byte(args)) {
				args = "{}"
			}
			otc.Function.Arguments = json.RawMessage(args)
			om.ToolCalls = append(om.ToolCalls, otc)
		}
		msgs = append(msgs, om)
	}
	opts := map[string]any{}
	for k, v := range c.Options {
		opts[k] = v
	}
	if req.ContextWindow > 0 {
		opts["num_ctx"] = req.ContextWindow
	}
	if req.MaxTokens > 0 {
		opts["num_predict"] = req.MaxTokens
	}
	if req.Temperature != nil {
		opts["temperature"] = *req.Temperature
	}
	keep := c.KeepAlive
	if keep == "" {
		keep = "30m"
	}
	body := map[string]any{
		"model":      req.Model,
		"messages":   msgs,
		"stream":     true,
		"options":    opts,
		"keep_alive": keep,
	}
	if len(req.Tools) > 0 {
		tools := make([]oaTool, len(req.Tools))
		for i, t := range req.Tools {
			tools[i] = oaTool{Type: "function", Function: t}
		}
		body["tools"] = tools
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/api/chat", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	hc := c.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	hresp, err := hc.Do(hreq)
	if err != nil {
		return nil, err
	}
	defer hresp.Body.Close()
	if hresp.StatusCode/100 != 2 {
		b, _ := io.ReadAll(io.LimitReader(hresp.Body, 64<<10))
		return nil, &HTTPError{Status: hresp.StatusCode, Body: string(b)}
	}
	sc := bufio.NewScanner(hresp.Body)
	sc.Buffer(make([]byte, 64<<10), 16<<20)
	var (
		text, thinking strings.Builder
		calls          []ToolCall
		resp           Response
	)
	for sc.Scan() {
		var ch struct {
			Message         olMessage `json:"message"`
			Done            bool      `json:"done"`
			DoneReason      string    `json:"done_reason"`
			PromptEvalCount int       `json:"prompt_eval_count"`
			EvalCount       int       `json:"eval_count"`
			Error           string    `json:"error"`
		}
		if err := json.Unmarshal(sc.Bytes(), &ch); err != nil {
			continue
		}
		if ch.Error != "" {
			return nil, fmt.Errorf("ollama: %s", ch.Error)
		}
		if ch.Message.Content != "" || ch.Message.Thinking != "" {
			text.WriteString(ch.Message.Content)
			thinking.WriteString(ch.Message.Thinking)
			if onDelta != nil {
				onDelta(Delta{Text: ch.Message.Content, Reasoning: ch.Message.Thinking})
			}
		}
		for _, tc := range ch.Message.ToolCalls {
			calls = append(calls, ToolCall{
				ID:   fmt.Sprintf("call_%d", len(calls)),
				Name: tc.Function.Name,
				Args: string(tc.Function.Arguments),
			})
		}
		if ch.Done {
			resp.FinishReason = ch.DoneReason
			resp.Usage = Usage{PromptTokens: ch.PromptEvalCount, CompletionTokens: ch.EvalCount}
			break
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	resp.Message = Message{Role: RoleAssistant, Content: text.String(), Reasoning: thinking.String(), ToolCalls: calls}
	return &resp, nil
}
