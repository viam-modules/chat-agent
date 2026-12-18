package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOpenAIStreamToolCalls(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range []string{
			`{"choices":[{"delta":{"reasoning_content":"hmm"}}]}`,
			`{"choices":[{"delta":{"content":"Let me "}}]}`,
			`{"choices":[{"delta":{"content":"look."}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"read_file","arguments":"{\"pa"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\":\"x\"}"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"grep","arguments":"{}"}}]}}]}`,
			`{"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":5},"cost":0.5}}`,
		} {
			fmt.Fprintf(w, "data: %s\n\n", l)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	c := &OpenAI{BaseURL: srv.URL, PromptCache: true, Local: true}
	var streamed strings.Builder
	resp, err := c.Chat(context.Background(), &Request{
		Model: "m", System: "sys",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
		Tools:    []Tool{{Name: "read_file", Parameters: map[string]any{"type": "object"}}},
	}, func(d Delta) { streamed.WriteString(d.Text) })
	if err != nil {
		t.Fatal(err)
	}
	if streamed.String() != "Let me look." || resp.Message.Content != "Let me look." || resp.Message.Reasoning != "hmm" {
		t.Fatalf("text %q %+v", streamed.String(), resp.Message)
	}
	if len(resp.Message.ToolCalls) != 2 || resp.Message.ToolCalls[0].Args != `{"path":"x"}` || resp.Message.ToolCalls[1].Name != "grep" {
		t.Fatalf("calls %+v", resp.Message.ToolCalls)
	}
	if resp.Usage.CachedTokens != 5 || resp.Usage.Cost != 0.5 {
		t.Fatalf("usage %+v", resp.Usage)
	}
	if body["cache_prompt"] != true {
		t.Fatal("cache_prompt not sent")
	}
	sys := body["messages"].([]any)[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	if sys["cache_control"] == nil {
		t.Fatal("no cache_control on system")
	}
}

func TestOpenAIRetries(t *testing.T) {
	n := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		if n == 1 {
			http.Error(w, "busy", 503)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	resp, err := (&OpenAI{BaseURL: srv.URL}).Chat(context.Background(), &Request{Model: "m"}, nil)
	if err != nil || resp.Message.Content != "ok" || n != 2 {
		t.Fatalf("%v %+v %d", err, resp, n)
	}
}

func TestOllama(t *testing.T) {
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			t.Errorf("path %s", r.URL.Path)
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"hi "}}`)
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"grep","arguments":{"pattern":"x"}}}]}}`)
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":11,"eval_count":4}`)
	}))
	defer srv.Close()
	resp, err := (&Ollama{BaseURL: srv.URL + "/v1"}).Chat(context.Background(), &Request{Model: "q", ContextWindow: 32768,
		Messages: []Message{{Role: RoleAssistant, ToolCalls: []ToolCall{{Name: "a", Args: `{"x":1}`}}}, {Role: RoleTool, Name: "a", Content: "r"}}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Message.Content != "hi " || len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].Args != `{"pattern":"x"}` || resp.Usage.PromptTokens != 11 {
		t.Fatalf("%+v", resp)
	}
	if body["options"].(map[string]any)["num_ctx"].(float64) != 32768 || body["keep_alive"] != "30m" {
		t.Fatalf("body %v", body)
	}
}

func TestTextToolParse(t *testing.T) {
	text := "I'll read it.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.go\"}}\n</tool_call>\n<tool_call>{\"name\":\"grep\",\"arguments\":\"{\\\"pattern\\\":\\\"x\\\"}\"}"
	prose, calls := ParseTextToolCalls(text)
	if prose != "I'll read it." || len(calls) != 2 || calls[0].Args != `{"path": "a.go"}` || calls[1].Args != `{"pattern":"x"}` {
		t.Fatalf("%q %+v", prose, calls)
	}
	var f deltaFilter
	out := f.push("hello <tool") + f.push("_call> {...}") + f.push("more")
	if out != "hello " {
		t.Fatalf("filter %q", out)
	}
	enc := encodeToolMessages([]Message{
		{Role: RoleAssistant, ToolCalls: []ToolCall{{Name: "a", Args: "{}"}, {Name: "b", Args: "{}"}}},
		{Role: RoleTool, Name: "a", Content: "1"}, {Role: RoleTool, Name: "b", Content: "2"},
	})
	if len(enc) != 2 || enc[1].Role != RoleUser || !strings.Contains(enc[1].Content, `name="b"`) {
		t.Fatalf("%+v", enc)
	}
}

func TestParseArgsLenient(t *testing.T) {
	var v struct{ Path string }
	for _, s := range []string{`{"path":"a"}`, "```json\n{\"path\":\"a\"}\n```", `"{\"path\":\"a\"}"`, `{"path":"a"} trailing`} {
		v.Path = ""
		if err := ParseArgs(s, &v); err != nil || v.Path != "a" {
			t.Fatalf("%q: %v %q", s, err, v.Path)
		}
	}
}
