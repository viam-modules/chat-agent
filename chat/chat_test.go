package chat

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"go.mongodb.org/mongo-driver/v2/bson"
	"go.mongodb.org/mongo-driver/v2/mongo"
	"go.mongodb.org/mongo-driver/v2/mongo/options"
	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/services/chatmodel"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
	"github.com/viam-modules/chat-agent/agent/viammodel"
)

func TestValidateChatModels(t *testing.T) {
	ok := &Config{ChatModels: []string{"vllm"}, DefaultModel: "vllm:me"}
	deps, _, err := ok.Validate("c")
	if err != nil || len(deps) != 1 || deps[0] != "vllm" {
		t.Fatalf("%v %v", deps, err)
	}
	for _, bad := range []*Config{
		{},
		{ChatModels: []string{""}},
		{ChatModels: []string{"vllm", "vllm"}},
		{ChatModels: []string{"vllm"}, DefaultModel: "anthropic/claude"},
	} {
		if _, _, err := bad.Validate("c"); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestDiscoverModels(t *testing.T) {
	vllm := newFakeChatModel("vllm", nil)
	vllm.models = []chatmodel.ModelInfo{
		{ID: "Qwen/Qwen3.8-27B", ContextLength: 65536, IsDefault: true, SupportsReasoning: true},
		{ID: "me", BaseModel: "Qwen/Qwen3.8-27B", ContextLength: 65536},
	}
	down := newFakeChatModel("down", nil)
	down.listErr = errors.New("starting")
	models, def, err := viammodel.Discover(context.Background(), []string{"down", "vllm"}, map[string]chatmodel.Service{"vllm": vllm, "down": down}, 0)
	if err == nil || !strings.Contains(err.Error(), "down") {
		t.Fatalf("err %v", err)
	}
	if def != "vllm" || len(models) != 2 || models["vllm"].Model != "Qwen/Qwen3.8-27B" || models["vllm:me"].Model != "me" || models["vllm"].ContextWindow != 65536 {
		t.Fatalf("%q %+v", def, models)
	}
	// Thinking models get room to reason (a quarter of 64k); others the agent default.
	if models["vllm"].MaxTokens != 16384 || models["vllm:me"].MaxTokens != 0 {
		t.Fatalf("reply caps %d %d", models["vllm"].MaxTokens, models["vllm:me"].MaxTokens)
	}
	models, _, _ = viammodel.Discover(context.Background(), []string{"vllm"}, map[string]chatmodel.Service{"vllm": vllm}, 4000)
	if models["vllm"].MaxTokens != 4000 || models["vllm:me"].MaxTokens != 4000 {
		t.Fatalf("configured cap %+v", models)
	}
}

func TestChatModelClient(t *testing.T) {
	vllm := newFakeChatModel("vllm", func(n int, req chatmodel.ChatRequest) fakeReply {
		return fakeReply{Text: "Looking it up.", Reasoning: "need search", Calls: []fakeCall{{Name: "search_mail", Args: map[string]any{"query": "x"}}}}
	})
	c := viammodel.NewClient(vllm, "me")
	temp := 0.2
	var text, reasoning string
	resp, err := c.Chat(context.Background(), &llm.Request{
		System: "sys", MaxTokens: 100, Temperature: &temp,
		Messages: []llm.Message{
			{Role: llm.RoleUser, Content: "hi"},
			{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "c1", Name: "t", Args: `{"a":1}`}}},
			{Role: llm.RoleTool, ToolCallID: "c1", Name: "t", Content: "result"},
		},
		Tools: []llm.Tool{{Name: "t", Description: "d", Parameters: map[string]any{"type": "object"}}},
	}, func(d llm.Delta) { text += d.Text; reasoning += d.Reasoning })
	if err != nil {
		t.Fatal(err)
	}
	if text != "Looking it up." || reasoning != "need search" || resp.Message.Content != text || resp.Message.Reasoning != reasoning {
		t.Fatalf("%q %q %+v", text, reasoning, resp)
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Args != `{"query":"x"}` || resp.Message.ToolCalls[0].ID == "" || resp.FinishReason != "tool_calls" || resp.Usage.PromptTokens != 100 {
		t.Fatalf("%+v", resp)
	}
	req := vllm.request(0)
	if req.Model != "me" || len(req.Messages) != 4 || req.Messages[0].Role != chatmodel.RoleSystem || req.Messages[0].Text() != "sys" ||
		req.Messages[2].ToolCalls[0].Arguments != `{"a":1}` || req.Messages[3].ToolCallID != "c1" || req.Messages[3].Text() != "result" ||
		len(req.Tools) != 1 || *req.Sampling.MaxTokens != 100 || *req.Sampling.Temperature != 0.2 {
		t.Fatalf("%+v", req)
	}
}

func testMongo(t *testing.T) (*mongo.Client, string) {
	t.Helper()
	uri := os.Getenv("MONGODB_TEST_URI")
	if uri == "" {
		if os.Getenv("CI") != "" {
			t.Fatal("MONGODB_TEST_URI must be set in CI")
		}
		t.Skip("set MONGODB_TEST_URI (e.g. mongodb://localhost:27017) to run Mongo tests")
	}
	client, err := mongo.Connect(options.Client().ApplyURI(uri))
	if err != nil {
		t.Fatal(err)
	}
	db := "chat_agent_test_" + agent.NewID()
	t.Cleanup(func() {
		ctx := context.Background()
		_ = client.Database(db).Drop(ctx)
		_ = client.Disconnect(ctx)
	})
	return client, db
}

func TestChatComponent(t *testing.T) {
	client, db := testMongo(t)
	ctx := context.Background()

	// A tool component, the way a private data source plugs in.
	notes := &fakeDoer{fn: func(cmd map[string]any) (map[string]any, error) {
		switch cmd["command"] {
		case "tools":
			return map[string]any{
				"tools": []any{map[string]any{
					"name": "search_notes", "description": "Search the user's notes.", "read_only": true,
					"parameters": map[string]any{"type": "object", "properties": map[string]any{"query": map[string]any{"type": "string"}}, "required": []any{"query"}},
				}},
				"prompt": "Notes: search_notes finds the user's notes.",
			}, nil
		case "call_tool":
			if cmd["name"] != "search_notes" || cmd["arguments"].(map[string]any)["query"] != "offsite" {
				return nil, errors.New("unexpected call")
			}
			return map[string]any{"result": `2026-03-03 "Lisbon offsite": in Lisbon on May 12`}, nil
		}
		return nil, errors.New("unknown command")
	}}

	vllm := newFakeChatModel("vllm", func(n int, req chatmodel.ChatRequest) fakeReply {
		switch n {
		case 0:
			return fakeReply{Calls: []fakeCall{{Name: "search_notes", Args: map[string]any{"query": "offsite"}}}}
		default:
			return fakeReply{Text: "The offsite is in Lisbon on May 12 (2026-03-03, \"Lisbon offsite\")."}
		}
	})

	uri := os.Getenv("MONGODB_TEST_URI")
	cfg := &Config{
		MongoURI: uri, Database: db, UserName: "Alice", UserEmails: []string{"me@x.com"},
		ToolComponents: []ToolSource{{Name: "notes"}},
		ChatModels:     []string{"vllm"},
	}
	deps, _, err := cfg.Validate("c")
	if err != nil {
		t.Fatal(err)
	}
	if len(deps) != 2 || deps[0] != "notes" || deps[1] != "vllm" {
		t.Fatalf("deps %v", deps)
	}
	res, err := NewComponent(ctx, generic.Named("chat"), cfg, Deps{Search: map[string]Doer{"notes": notes}, ChatModels: map[string]chatmodel.Service{"vllm": vllm}}, logging.NewTestLogger(t))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Close(ctx)

	out, err := res.DoCommand(ctx, map[string]any{"command": "chat", "text": "where is the offsite?", "owner": "alice"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out["reply"].(string), "Lisbon on May 12") {
		t.Fatalf("%+v", out)
	}
	id := out["session_id"].(string)
	// The model saw the tool result, the component's prompt, and the user.
	msgs := vllm.request(1).Messages
	sys := msgs[0].Text()
	if msgs[0].Role != chatmodel.RoleSystem || !strings.Contains(sys, "The user is Alice.") || !strings.Contains(sys, "me@x.com") || !strings.Contains(sys, "search_notes finds") {
		t.Fatalf("system: %s", sys)
	}
	if last := msgs[len(msgs)-1].Text(); !strings.Contains(last, "Lisbon offsite") {
		t.Fatalf("tool result: %s", last)
	}
	out, err = res.DoCommand(ctx, map[string]any{"command": "get_session", "session_id": id, "messages": true})
	if err != nil || out["session"].(map[string]any)["kind"] != "chat" || len(out["messages"].([]any)) != 4 {
		t.Fatalf("get_session %+v %v", out, err)
	}
	if _, err := res.DoCommand(ctx, map[string]any{"command": "unload_session", "session_id": id}); err != nil {
		t.Fatal(err)
	}
	n, _ := client.Database(db).Collection("chat_messages").CountDocuments(ctx, bson.M{"sid": id})
	if n != 4 {
		t.Fatalf("stored messages %d", n)
	}
	if out, err := res.DoCommand(ctx, map[string]any{"command": "status"}); err != nil || out["default_model"] != "vllm" {
		t.Fatalf("status %+v %v", out, err)
	}
	if _, err := res.DoCommand(ctx, map[string]any{"command": "nope"}); err == nil {
		t.Fatal("unknown verb accepted")
	}
}
