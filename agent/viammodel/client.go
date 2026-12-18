// Package viammodel runs agent models through Viam ChatModel services
// (rdk:service:chat_model, e.g. viam:vllm:vllm): an llm.Client over a
// service, and discovery of the models a set of services serve.
package viammodel

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"go.viam.com/rdk/services/chatmodel"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// NewClient returns an llm.Client that sends every call to svc's streaming
// Chat. model is the service's model id; empty means its default.
func NewClient(svc chatmodel.Service, model string) llm.Client {
	return &client{svc: svc, model: model}
}

// NewClientWith is NewClient with a hook that adjusts each request before
// it is sent, e.g. to turn thinking off or ask for JSON.
func NewClientWith(svc chatmodel.Service, model string, edit func(*chatmodel.ChatRequest)) llm.Client {
	return &client{svc: svc, model: model, edit: edit}
}

// client is an agent model backend that talks to a Viam ChatModel service.
// It never reaches a model server directly: the service owns that.
type client struct {
	svc   chatmodel.Service
	model string // the service's model id; empty means its default
	edit  func(*chatmodel.ChatRequest)
}

func (c *client) Chat(ctx context.Context, req *llm.Request, onDelta func(llm.Delta)) (*llm.Response, error) {
	cr := toChatRequest(c.model, req)
	if c.edit != nil {
		c.edit(&cr)
	}
	stream, err := c.svc.Chat(ctx, cr, nil)
	if err != nil {
		return nil, err
	}
	defer func() { _ = stream.Close() }()
	var acc chatmodel.Accumulator
	for {
		chunk, err := stream.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		acc.Add(chunk)
		if onDelta != nil && (chunk.ContentDelta != "" || chunk.ReasoningDelta != "") {
			onDelta(llm.Delta{Text: chunk.ContentDelta, Reasoning: chunk.ReasoningDelta})
		}
	}
	return fromChatResult(acc.Result()), nil
}

func toChatRequest(model string, req *llm.Request) chatmodel.ChatRequest {
	out := chatmodel.ChatRequest{Model: model}
	if req.System != "" {
		out.Messages = append(out.Messages, chatmodel.TextMessage(chatmodel.RoleSystem, req.System))
	}
	for _, m := range req.Messages {
		cm := chatmodel.Message{Role: chatmodel.Role(m.Role), ToolCallID: m.ToolCallID, Name: m.Name, Reasoning: m.Reasoning}
		if m.Content != "" {
			cm.Content = []chatmodel.ContentPart{{Text: m.Content}}
		}
		for _, tc := range m.ToolCalls {
			cm.ToolCalls = append(cm.ToolCalls, chatmodel.ToolCall{ID: tc.ID, Name: tc.Name, Arguments: tc.Args})
		}
		out.Messages = append(out.Messages, cm)
	}
	for _, t := range req.Tools {
		out.Tools = append(out.Tools, chatmodel.Tool{Name: t.Name, Description: t.Description, Parameters: plainJSON(t.Parameters)})
	}
	if req.MaxTokens > 0 || req.Temperature != nil {
		out.Sampling = &chatmodel.SamplingParams{Temperature: req.Temperature}
		if req.MaxTokens > 0 {
			n := uint32(req.MaxTokens) //nolint:gosec // positive, bounded by the context window
			out.Sampling.MaxTokens = &n
		}
	}
	return out
}

// plainJSON round-trips m through JSON so it holds only the types
// structpb accepts (map[string]any, []any, float64, string, bool, nil).
// Tool schemas built in Go often use []string (e.g. "required" or
// "enum"), which the service client cannot send to a ChatModel in
// another process.
func plainJSON(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	b, err := json.Marshal(m)
	if err != nil {
		return m
	}
	var out map[string]any
	if err := json.Unmarshal(b, &out); err != nil {
		return m
	}
	return out
}

func fromChatResult(r *chatmodel.ChatResult) *llm.Response {
	m := llm.Message{Role: llm.RoleAssistant, Content: r.Message.Text(), Reasoning: r.Message.Reasoning}
	for i, tc := range r.Message.ToolCalls {
		if tc.ID == "" {
			tc.ID = fmt.Sprintf("call_%d", i)
		}
		m.ToolCalls = append(m.ToolCalls, llm.ToolCall{ID: tc.ID, Name: tc.Name, Args: tc.Arguments})
	}
	return &llm.Response{
		Message:      m,
		FinishReason: string(r.FinishReason),
		Usage: llm.Usage{
			PromptTokens:     r.Usage.PromptTokens,
			CompletionTokens: r.Usage.CompletionTokens,
			CachedTokens:     r.Usage.CachedPromptTokens,
		},
	}
}
