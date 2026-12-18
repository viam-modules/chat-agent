// Package llm talks to chat models. Two wire protocols cover practically
// every model: the OpenAI-compatible /chat/completions API (OpenRouter,
// llama.cpp server, vLLM, LM Studio, SGLang, OpenAI itself) and Ollama's
// native /api/chat (which, unlike Ollama's OpenAI shim, honors num_ctx and
// keep_alive). Models without native tool calling are handled by
// TextTools, which teaches the model a plain-text tool-call format.
package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// Message roles.
const (
	RoleSystem    = "system"
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"
)

// ToolCall is a model's request to run a tool.
type ToolCall struct {
	ID   string `json:"id" bson:"id"`
	Name string `json:"name" bson:"name"`
	// Args is the JSON-encoded argument object, exactly as the model sent it.
	Args string `json:"args" bson:"args"`
}

// Message is one chat message.
type Message struct {
	Role       string     `json:"role" bson:"role"`
	Content    string     `json:"content,omitempty" bson:"content,omitempty"`
	Reasoning  string     `json:"reasoning,omitempty" bson:"reasoning,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty" bson:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty" bson:"tool_call_id,omitempty"`
	Name       string     `json:"name,omitempty" bson:"name,omitempty"` // tool name on tool results
}

// Tool describes a callable tool with a JSON Schema for its arguments.
type Tool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// Request is one model call.
type Request struct {
	Model       string
	System      string
	Messages    []Message
	Tools       []Tool
	MaxTokens   int
	Temperature *float64
	// ContextWindow is passed to backends that need it set explicitly
	// (Ollama num_ctx).
	ContextWindow int
}

// Usage is token accounting for one call.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens" bson:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens" bson:"completion_tokens"`
	CachedTokens     int `json:"cached_tokens" bson:"cached_tokens"`
	// CacheWriteTokens are prompt tokens written to the provider's cache
	// (billed at a premium by Anthropic), when the provider reports them.
	CacheWriteTokens int     `json:"cache_write_tokens,omitempty" bson:"cache_write_tokens,omitempty"`
	Cost             float64 `json:"cost" bson:"cost"` // USD, when the provider reports it
}

// Add accumulates u2 into u.
func (u *Usage) Add(u2 Usage) {
	u.PromptTokens += u2.PromptTokens
	u.CompletionTokens += u2.CompletionTokens
	u.CachedTokens += u2.CachedTokens
	u.CacheWriteTokens += u2.CacheWriteTokens
	u.Cost += u2.Cost
}

// Response is a finished model call.
type Response struct {
	Message      Message
	Usage        Usage
	FinishReason string
}

// Delta is a streamed fragment of the reply.
type Delta struct {
	Text      string
	Reasoning string
}

// Client is a chat model backend.
type Client interface {
	// Chat runs one completion, calling onDelta (may be nil) as text
	// streams in, and returns the full assistant message.
	Chat(ctx context.Context, req *Request, onDelta func(Delta)) (*Response, error)
}

// HTTPError is a non-2xx reply from a backend.
type HTTPError struct {
	Status int
	Body   string
}

func (e *HTTPError) Error() string {
	b := e.Body
	if len(b) > 500 {
		b = b[:500] + "…"
	}
	return fmt.Sprintf("model backend returned HTTP %d: %s", e.Status, strings.TrimSpace(b))
}

// Retryable reports whether the request may succeed if retried.
func (e *HTTPError) Retryable() bool {
	return e.Status == 408 || e.Status == 409 || e.Status == 429 || e.Status >= 500
}

// ParseArgs decodes a tool call's arguments, tolerating the small JSON
// mistakes local models make (empty string, code fences, trailing text).
func ParseArgs(raw string, v any) error {
	s := strings.TrimSpace(raw)
	if s == "" {
		s = "{}"
	}
	if strings.HasPrefix(s, "```") {
		s = strings.TrimPrefix(s, "```json")
		s = strings.TrimPrefix(s, "```")
		s = strings.TrimSuffix(strings.TrimSpace(s), "```")
	}
	err := json.Unmarshal([]byte(s), v)
	if err == nil {
		return nil
	}
	// Some models double-encode: "{\"path\":...}".
	var inner string
	if json.Unmarshal([]byte(s), &inner) == nil {
		if err2 := json.Unmarshal([]byte(inner), v); err2 == nil {
			return nil
		}
	}
	// Trailing junk after a complete object.
	dec := json.NewDecoder(strings.NewReader(s))
	if err2 := dec.Decode(v); err2 == nil {
		return nil
	}
	return fmt.Errorf("invalid tool arguments: %w", err)
}
