package viammodel

import (
	"testing"

	"google.golang.org/protobuf/types/known/structpb"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// Tool schemas built in Go use []string for "required" and "enum";
// the request must still convert to a protobuf Struct, as the
// ChatModel client does when the service runs in another module.
func TestToolParametersSurviveProto(t *testing.T) {
	req := &llm.Request{Tools: []llm.Tool{{
		Name: "set",
		Parameters: map[string]any{
			"type":       "object",
			"required":   []string{"name"},
			"properties": map[string]any{"name": map[string]any{"type": "string", "enum": []string{"a", "b"}}, "n": map[string]any{"type": "integer", "minimum": 1}},
		},
	}}}
	out := toChatRequest("", req)
	if len(out.Tools) != 1 {
		t.Fatalf("tools = %d, want 1", len(out.Tools))
	}
	if _, err := structpb.NewStruct(out.Tools[0].Parameters); err != nil {
		t.Fatalf("parameters do not convert to proto: %v", err)
	}
	if _, err := structpb.NewStruct(req.Tools[0].Parameters); err == nil {
		t.Fatal("test schema should not convert as-is; it no longer covers the bug")
	}
	if plainJSON(nil) != nil {
		t.Fatal("nil parameters should stay nil")
	}
}
