package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// OpenRouterURL is OpenRouter's OpenAI-compatible endpoint.
const OpenRouterURL = "https://openrouter.ai/api/v1"

// OpenAI is a client for any OpenAI-compatible /chat/completions endpoint.
type OpenAI struct {
	BaseURL string // e.g. https://openrouter.ai/api/v1 or http://localhost:8080/v1
	APIKey  string
	Headers map[string]string
	// Extra fields merged into every request body (e.g. provider routing on
	// OpenRouter, or sampler settings for llama.cpp).
	Extra map[string]any
	// Local enables llama.cpp/vLLM niceties: cache_prompt so the server
	// reuses the KV cache for the shared prefix of consecutive turns.
	Local bool
	// PromptCache adds Anthropic-style cache_control breakpoints (honored by
	// OpenRouter for Anthropic and Gemini models), so the long, stable
	// prefix of a session is billed at the cached rate.
	PromptCache bool
	HTTP        *http.Client
	Retries     int // default 3
}

// NewOpenRouter returns a client for OpenRouter.
func NewOpenRouter(apiKey string) *OpenAI {
	return &OpenAI{
		BaseURL: OpenRouterURL,
		APIKey:  apiKey,
		Headers: map[string]string{
			"HTTP-Referer": "https://github.com/viam-modules/chat-agent",
			"X-Title":      "chat-agent",
		},
		Extra: map[string]any{"usage": map[string]any{"include": true}},
	}
}

type oaToolCall struct {
	Index    *int   `json:"index,omitempty"`
	ID       string `json:"id,omitempty"`
	Type     string `json:"type,omitempty"`
	Function struct {
		Name      string `json:"name,omitempty"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type oaMessage struct {
	Role       string       `json:"role"`
	Content    any          `json:"content"`
	ToolCalls  []oaToolCall `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
	Name       string       `json:"name,omitempty"`
}

type oaTool struct {
	Type     string `json:"type"`
	Function Tool   `json:"function"`
}

func cachedText(s string) []map[string]any {
	return []map[string]any{{"type": "text", "text": s, "cache_control": map[string]string{"type": "ephemeral"}}}
}

func (c *OpenAI) body(req *Request) map[string]any {
	msgs := make([]oaMessage, 0, len(req.Messages)+1)
	if req.System != "" {
		var content any = req.System
		if c.PromptCache {
			content = cachedText(req.System)
		}
		msgs = append(msgs, oaMessage{Role: RoleSystem, Content: content})
	}
	// With prompt caching, also mark the last user/tool message so the
	// whole history up to it is cached for the next turn.
	lastCacheable := -1
	if c.PromptCache {
		for i := len(req.Messages) - 1; i >= 0; i-- {
			if r := req.Messages[i].Role; (r == RoleUser || r == RoleTool) && req.Messages[i].Content != "" {
				lastCacheable = i
				break
			}
		}
	}
	for i, m := range req.Messages {
		om := oaMessage{Role: m.Role, ToolCallID: m.ToolCallID}
		if m.Role == RoleTool {
			om.Name = m.Name
		}
		switch {
		case i == lastCacheable:
			om.Content = cachedText(m.Content)
		case m.Content == "" && len(m.ToolCalls) > 0:
			om.Content = nil
		default:
			om.Content = m.Content
		}
		for _, tc := range m.ToolCalls {
			otc := oaToolCall{ID: tc.ID, Type: "function"}
			otc.Function.Name = tc.Name
			otc.Function.Arguments = tc.Args
			if otc.Function.Arguments == "" {
				otc.Function.Arguments = "{}"
			}
			om.ToolCalls = append(om.ToolCalls, otc)
		}
		msgs = append(msgs, om)
	}
	b := map[string]any{
		"model":          req.Model,
		"messages":       msgs,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	}
	if len(req.Tools) > 0 {
		tools := make([]oaTool, len(req.Tools))
		for i, t := range req.Tools {
			tools[i] = oaTool{Type: "function", Function: t}
		}
		b["tools"] = tools
	}
	if req.MaxTokens > 0 {
		b["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		b["temperature"] = *req.Temperature
	}
	if c.Local {
		b["cache_prompt"] = true
	}
	for k, v := range c.Extra {
		b[k] = v
	}
	return b
}

// Chat implements Client.
func (c *OpenAI) Chat(ctx context.Context, req *Request, onDelta func(Delta)) (*Response, error) {
	payload, err := json.Marshal(c.body(req))
	if err != nil {
		return nil, err
	}
	retries := c.Retries
	if retries == 0 {
		retries = 3
	}
	var lastErr error
	for attempt := 0; attempt <= retries; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Duration(1<<attempt) * 500 * time.Millisecond):
			}
		}
		streamed := false
		resp, err := c.do(ctx, payload, func(d Delta) {
			streamed = true
			if onDelta != nil {
				onDelta(d)
			}
		})
		if err == nil {
			return resp, nil
		}
		lastErr = err
		var he *HTTPError
		if streamed || ctx.Err() != nil || (errors.As(err, &he) && !he.Retryable()) {
			return nil, err
		}
	}
	return nil, lastErr
}

func (c *OpenAI) do(ctx context.Context, payload []byte, onDelta func(Delta)) (*Response, error) {
	url := strings.TrimRight(c.BaseURL, "/") + "/chat/completions"
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	hreq.Header.Set("Accept", "text/event-stream")
	if c.APIKey != "" {
		hreq.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	for k, v := range c.Headers {
		hreq.Header.Set(k, v)
	}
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
		body, _ := io.ReadAll(io.LimitReader(hresp.Body, 64<<10))
		return nil, &HTTPError{Status: hresp.StatusCode, Body: string(body)}
	}
	if !strings.Contains(hresp.Header.Get("Content-Type"), "event-stream") {
		// Some servers ignore stream=true; accept a plain JSON reply.
		return decodeNonStreaming(hresp.Body, onDelta)
	}
	return readSSE(hresp.Body, onDelta)
}

type oaChunk struct {
	Choices []struct {
		Delta struct {
			Content          string       `json:"content"`
			Reasoning        string       `json:"reasoning"`
			ReasoningContent string       `json:"reasoning_content"`
			ToolCalls        []oaToolCall `json:"tool_calls"`
		} `json:"delta"`
		Message *struct {
			Content          string       `json:"content"`
			ReasoningContent string       `json:"reasoning_content"`
			ToolCalls        []oaToolCall `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int     `json:"prompt_tokens"`
		CompletionTokens    int     `json:"completion_tokens"`
		Cost                float64 `json:"cost"`
		PromptTokensDetails *struct {
			CachedTokens     int `json:"cached_tokens"`
			CacheWriteTokens int `json:"cache_write_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Code    any    `json:"code"`
	} `json:"error"`
}

func (ch *oaChunk) usage() Usage {
	if ch.Usage == nil {
		return Usage{}
	}
	u := Usage{PromptTokens: ch.Usage.PromptTokens, CompletionTokens: ch.Usage.CompletionTokens, Cost: ch.Usage.Cost}
	if ch.Usage.PromptTokensDetails != nil {
		u.CachedTokens = ch.Usage.PromptTokensDetails.CachedTokens
		u.CacheWriteTokens = ch.Usage.PromptTokensDetails.CacheWriteTokens
	}
	return u
}

type callAccum struct {
	order []int
	calls map[int]*ToolCall
}

func (a *callAccum) add(tcs []oaToolCall) {
	if a.calls == nil {
		a.calls = map[int]*ToolCall{}
	}
	for i, tc := range tcs {
		idx := i
		if tc.Index != nil {
			idx = *tc.Index
		}
		cur, ok := a.calls[idx]
		if !ok {
			cur = &ToolCall{}
			a.calls[idx] = cur
			a.order = append(a.order, idx)
		}
		if tc.ID != "" {
			cur.ID = tc.ID
		}
		if tc.Function.Name != "" {
			cur.Name += tc.Function.Name
		}
		cur.Args += tc.Function.Arguments
	}
}

func (a *callAccum) list() []ToolCall {
	out := make([]ToolCall, 0, len(a.order))
	for n, idx := range a.order {
		tc := *a.calls[idx]
		if tc.ID == "" {
			tc.ID = fmt.Sprintf("call_%d", n)
		}
		out = append(out, tc)
	}
	return out
}

func readSSE(r io.Reader, onDelta func(Delta)) (*Response, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 16<<20)
	var (
		text, reasoning strings.Builder
		calls           callAccum
		resp            Response
	)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data:") {
			continue // comments (": OPENROUTER PROCESSING"), event names, blanks
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var ch oaChunk
		if err := json.Unmarshal([]byte(data), &ch); err != nil {
			continue
		}
		if ch.Error != nil {
			return nil, fmt.Errorf("model error: %s", ch.Error.Message)
		}
		if ch.Usage != nil {
			resp.Usage = ch.usage()
		}
		for _, c := range ch.Choices {
			d := Delta{Text: c.Delta.Content, Reasoning: c.Delta.Reasoning + c.Delta.ReasoningContent}
			if d.Text != "" || d.Reasoning != "" {
				text.WriteString(d.Text)
				reasoning.WriteString(d.Reasoning)
				if onDelta != nil {
					onDelta(d)
				}
			}
			calls.add(c.Delta.ToolCalls)
			if c.FinishReason != "" {
				resp.FinishReason = c.FinishReason
			}
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	resp.Message = Message{Role: RoleAssistant, Content: text.String(), Reasoning: reasoning.String(), ToolCalls: calls.list()}
	return &resp, nil
}

func decodeNonStreaming(r io.Reader, onDelta func(Delta)) (*Response, error) {
	var ch oaChunk
	if err := json.NewDecoder(r).Decode(&ch); err != nil {
		return nil, err
	}
	if ch.Error != nil {
		return nil, fmt.Errorf("model error: %s", ch.Error.Message)
	}
	resp := &Response{Usage: ch.usage()}
	resp.Message.Role = RoleAssistant
	if len(ch.Choices) > 0 && ch.Choices[0].Message != nil {
		m := ch.Choices[0].Message
		resp.Message.Content = m.Content
		resp.Message.Reasoning = m.ReasoningContent
		var calls callAccum
		calls.add(m.ToolCalls)
		resp.Message.ToolCalls = calls.list()
		resp.FinishReason = ch.Choices[0].FinishReason
		if onDelta != nil && m.Content != "" {
			onDelta(Delta{Text: m.Content})
		}
	}
	return resp, nil
}
