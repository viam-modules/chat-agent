package chat

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"

	"go.viam.com/rdk/resource"
	"go.viam.com/rdk/services/chatmodel"
)

// fakeChatModel is a scripted ChatModel service. reply gets the call
// number and request; the reply streams as word deltas and tool calls.
type fakeChatModel struct {
	resource.Named
	resource.TriviallyReconfigurable
	resource.TriviallyCloseable

	models  []chatmodel.ModelInfo
	listErr error
	reply   func(n int, req chatmodel.ChatRequest) fakeReply

	mu       sync.Mutex
	requests []chatmodel.ChatRequest
}

type fakeReply struct {
	Text      string
	Reasoning string
	Calls     []fakeCall
}

type fakeCall struct {
	Name string
	Args map[string]any
}

func newFakeChatModel(name string, reply func(int, chatmodel.ChatRequest) fakeReply) *fakeChatModel {
	return &fakeChatModel{
		Named:  chatmodel.Named(name).AsNamed(),
		models: []chatmodel.ModelInfo{{ID: "base", ContextLength: 32768, SupportsTools: true, IsDefault: true}},
		reply:  reply,
	}
}

func (f *fakeChatModel) request(n int) chatmodel.ChatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.requests[n]
}

func (f *fakeChatModel) Chat(ctx context.Context, req chatmodel.ChatRequest, extra map[string]any) (*chatmodel.ChatStream, error) {
	f.mu.Lock()
	n := len(f.requests)
	f.requests = append(f.requests, req)
	f.mu.Unlock()
	if f.reply == nil {
		return nil, errors.New("no script")
	}
	r := f.reply(n, req)
	var chunks []chatmodel.ChatChunk
	if r.Reasoning != "" {
		chunks = append(chunks, chatmodel.ChatChunk{ReasoningDelta: r.Reasoning})
	}
	for _, w := range strings.SplitAfter(r.Text, " ") {
		if w != "" {
			chunks = append(chunks, chatmodel.ChatChunk{ContentDelta: w})
		}
	}
	finish := chatmodel.FinishReasonStop
	for i, c := range r.Calls {
		args, _ := json.Marshal(c.Args)
		half := len(args) / 2
		chunks = append(chunks,
			chatmodel.ChatChunk{ToolCallDeltas: []chatmodel.ToolCallDelta{{Index: i, ID: "", Name: c.Name, ArgumentsDelta: string(args[:half])}}},
			chatmodel.ChatChunk{ToolCallDeltas: []chatmodel.ToolCallDelta{{Index: i, ArgumentsDelta: string(args[half:])}}})
		finish = chatmodel.FinishReasonToolCalls
	}
	chunks = append(chunks, chatmodel.ChatChunk{Model: req.Model, FinishReason: finish, Usage: &chatmodel.Usage{PromptTokens: 100, CompletionTokens: 10, TotalTokens: 110}})
	ch := make(chan chatmodel.ChatChunk, len(chunks))
	for _, c := range chunks {
		ch <- c
	}
	close(ch)
	return chatmodel.NewChatStreamFromChannel(ctx, ch), nil
}

func (f *fakeChatModel) ListModels(context.Context, map[string]any) ([]chatmodel.ModelInfo, error) {
	return f.models, f.listErr
}

func (f *fakeChatModel) CountTokens(context.Context, string, []chatmodel.Message, []chatmodel.Tool, map[string]any) (chatmodel.TokenCount, error) {
	return chatmodel.TokenCount{}, errors.New("unimplemented")
}

func (f *fakeChatModel) Embed(context.Context, chatmodel.EmbedRequest, map[string]any) (chatmodel.EmbedResult, error) {
	return chatmodel.EmbedResult{}, errors.New("unimplemented")
}

func (f *fakeChatModel) LoadAdapter(context.Context, chatmodel.Adapter, map[string]any) error {
	return errors.New("unimplemented")
}

func (f *fakeChatModel) UnloadAdapter(context.Context, string, map[string]any) error {
	return errors.New("unimplemented")
}
