package chat

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"

	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/components/sensor"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
	"go.viam.com/rdk/services/chatmodel"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
	agenttools "github.com/viam-modules/chat-agent/agent/tools"
)

type fakeDoer struct {
	mu   sync.Mutex
	last map[string]any
	fn   func(cmd map[string]any) (map[string]any, error)
}

func (f *fakeDoer) DoCommand(_ context.Context, cmd map[string]any) (map[string]any, error) {
	f.mu.Lock()
	f.last = cmd
	f.mu.Unlock()
	return f.fn(cmd)
}

func (f *fakeDoer) lastCmd() map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.last
}

func toolMap(ts []*agent.Tool) map[string]*agent.Tool {
	m := map[string]*agent.Tool{}
	for _, t := range ts {
		m[t.Def.Name] = t
	}
	return m
}

func TestSearchTools(t *testing.T) {
	d := &fakeDoer{fn: func(cmd map[string]any) (map[string]any, error) {
		if cmd["command"] == "search" {
			return map[string]any{"results": []any{
				map[string]any{"id": "a/b.go", "title": "b.go", "snippet": "func   Foo()\n{", "lines": "10-20"},
			}}, nil
		}
		return map[string]any{"title": "b.go", "text": "package a"}, nil
	}}
	tools := toolMap(SearchTools(SearchSource{Name: "code-search", Description: "the user's code"}, d))
	s, g := tools["search_code_search"], tools["get_code_search"]
	if s == nil || g == nil || !strings.Contains(s.Def.Description, "the user's code") {
		t.Fatalf("%v", tools)
	}
	out, err := s.Run(context.Background(), `{"query":"Foo","limit":500}`)
	if err != nil || out != "- id=a/b.go | b.go | func Foo() { | lines=10-20" {
		t.Fatalf("%q %v", out, err)
	}
	if d.lastCmd()["limit"] != 50 || d.lastCmd()["query"] != "Foo" {
		t.Fatalf("%v", d.lastCmd())
	}
	out, err = g.Run(context.Background(), `{"id":"a/b.go"}`)
	if err != nil || out != "title: b.go\n\npackage a" || d.lastCmd()["id"] != "a/b.go" {
		t.Fatalf("%q %v", out, err)
	}
	if _, err := s.Run(context.Background(), `{}`); err == nil {
		t.Fatal("empty query accepted")
	}
	// A component that answers in its own shape is shown as JSON.
	d.fn = func(map[string]any) (map[string]any, error) { return map[string]any{"hits": 3}, nil }
	if out, _ := s.Run(context.Background(), `{"query":"x"}`); !strings.Contains(out, `"hits": 3`) {
		t.Fatal(out)
	}
}

type fakeMachine struct{ res map[string]resource.Resource }

func (f fakeMachine) ResourceNames() []resource.Name {
	var out []resource.Name
	for n, r := range f.res {
		if _, ok := r.(resource.Sensor); ok {
			out = append(out, sensor.Named(n))
		} else {
			out = append(out, generic.Named(n))
		}
	}
	return out
}

func (f fakeMachine) ResourceByName(n resource.Name) (resource.Resource, error) {
	if r, ok := f.res[n.Name]; ok {
		return r, nil
	}
	return nil, errors.New("not found")
}

type fakeSensor struct {
	resource.Named
	resource.AlwaysRebuild
	resource.TriviallyCloseable
	cmd map[string]any
}

func (s *fakeSensor) Readings(context.Context, map[string]any) (map[string]any, error) {
	return map[string]any{"temp_c": 21.5}, nil
}

func (s *fakeSensor) DoCommand(_ context.Context, cmd map[string]any) (map[string]any, error) {
	s.cmd = cmd
	return map[string]any{"ok": true}, nil
}

func TestMachineTools(t *testing.T) {
	temp := &fakeSensor{Named: sensor.Named("temp").AsNamed()}
	fm := fakeMachine{res: map[string]resource.Resource{"temp": temp}}
	if tools := (&Machine{Access: ViamOff}).Tools(); len(tools) != 0 {
		t.Fatal("off has tools")
	}
	read := toolMap((&Machine{Access: ViamRead, Robot: fm}).Tools())
	if _, ok := read["viam_do_command"]; ok || len(read) != 3 {
		t.Fatalf("read access: %v", read)
	}
	ctx := context.Background()
	out, err := read["viam_list_resources"].Run(ctx, `{}`)
	if err != nil || out != "temp (rdk:component:sensor)" {
		t.Fatalf("%q %v", out, err)
	}
	out, err = read["viam_get_readings"].Run(ctx, `{"name":"temp"}`)
	if err != nil || !strings.Contains(out, "21.5") {
		t.Fatalf("%q %v", out, err)
	}
	if _, err := read["viam_get_readings"].Run(ctx, `{"name":"nope"}`); err == nil {
		t.Fatal("unknown resource")
	}
	full := toolMap((&Machine{Access: ViamFull, Robot: fm}).Tools())
	out, err = full["viam_do_command"].Run(ctx, `{"name":"temp","command":"{\"command\":\"calibrate\"}"}`)
	if err != nil || !strings.Contains(out, "true") || temp.cmd["command"] != "calibrate" {
		t.Fatalf("%q %v %v", out, err, temp.cmd)
	}
	if _, err := full["viam_do_command"].Run(ctx, `{"name":"temp","command":5}`); err == nil {
		t.Fatal("non-object command accepted")
	}
	// Outside viam-server there is no machine to dial.
	t.Setenv("VIAM_MACHINE_FQDN", "")
	if _, err := toolMap((&Machine{Access: ViamRead}).Tools())["viam_list_resources"].Run(ctx, `{}`); err == nil {
		t.Fatal("dialed without credentials")
	}
}

func TestValidateTools(t *testing.T) {
	model := []string{"vllm"}
	ok := &Config{ChatModels: model, ViamAccess: "full",
		SearchComponents: []SearchSource{{Name: "code"}},
		MCPServers: []agenttools.MCPServer{
			{Name: "fs", Command: "mcp-fs"},
			{Name: "local", URL: "http://localhost:3000/mcp"},
			{Name: "lan", URL: "http://192.168.1.5/mcp"},
			{Name: "ts", URL: "http://box.tail1234.ts.net/mcp"},
			{Name: "remote", URL: "https://mcp.example.com/mcp", AllowRemote: true},
		}}
	deps, _, err := ok.Validate("c")
	if err != nil || len(deps) != 2 || deps[0] != "code" || deps[1] != "vllm" {
		t.Fatalf("%v %v", deps, err)
	}
	for _, bad := range []*Config{
		{ChatModels: model, ViamAccess: "write"},
		{ChatModels: model, SearchComponents: []SearchSource{{}}},
		{ChatModels: model, SearchComponents: []SearchSource{{Name: "a"}, {Name: "A"}}},
		{ChatModels: model, MCPServers: []agenttools.MCPServer{{Name: "x"}}},
		{ChatModels: model, MCPServers: []agenttools.MCPServer{{Name: "x", Command: "a", URL: "http://localhost"}}},
		{ChatModels: model, MCPServers: []agenttools.MCPServer{{Name: "x", URL: "https://mcp.example.com/mcp"}}},
		{ChatModels: model, MCPServers: []agenttools.MCPServer{{Name: "x", Command: "a"}, {Name: "x", Command: "b"}}},
	} {
		if _, _, err := bad.Validate("c"); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestDefaultPrompt(t *testing.T) {
	p := (&Config{ViamAccess: ViamOff}).defaultPrompt(nil)
	if strings.Contains(p, "viam") {
		t.Fatal(p)
	}
	p = (&Config{ViamAccess: ViamFull}).defaultPrompt([]string{"Mail: search_mail.", " "})
	if !strings.Contains(p, "Mail: search_mail.") || !strings.Contains(p, "viam_do_command") || strings.Contains(p, "\n\n \n\n") {
		t.Fatal(p)
	}
}

func TestComponentTools(t *testing.T) {
	ctx := context.Background()
	d := &fakeDoer{fn: func(cmd map[string]any) (map[string]any, error) {
		switch cmd["command"] {
		case "tools":
			if cmd["user_name"] != "Alice" {
				return nil, errors.New("no user")
			}
			return map[string]any{"tools": []any{map[string]any{"name": "lookup", "description": "d"}}, "prompt": "p"}, nil
		case "call_tool":
			return map[string]any{"rows": 2.0}, nil
		}
		return nil, errors.New("?")
	}}
	ts, prompt, err := ComponentTools(ctx, ToolSource{Name: "x"}, d, "Alice", nil)
	if err != nil || len(ts) != 1 || prompt != "p" || ts[0].ReadOnly || ts[0].Def.Parameters["type"] != "object" {
		t.Fatalf("%v %q %v", ts, prompt, err)
	}
	out, err := ts[0].Run(ctx, `{"q": 1}`)
	if err != nil || !strings.Contains(out, `"rows": 2`) || d.lastCmd()["arguments"].(map[string]any)["q"] != 1.0 {
		t.Fatalf("%q %v %v", out, err, d.lastCmd())
	}
	if _, p, _ := ComponentTools(ctx, ToolSource{Name: "x", Prompt: "-"}, d, "Alice", nil); p != "" {
		t.Fatal(p)
	}
	bad := &fakeDoer{fn: func(map[string]any) (map[string]any, error) {
		return map[string]any{"tools": []any{map[string]any{"name": "has space"}}}, nil
	}}
	if _, _, err := ComponentTools(ctx, ToolSource{Name: "x"}, bad, "", nil); err == nil {
		t.Fatal("bad tool name accepted")
	}
	tools := dedupeTools([]*agent.Tool{{Def: llm.Tool{Name: "a"}}, {Def: llm.Tool{Name: "b"}}, {Def: llm.Tool{Name: "a"}}}, func(string) {})
	if len(tools) != 2 {
		t.Fatal(len(tools))
	}
}

// TestGenericChat runs a chat with a search component; sessions in Mongo.
func TestGenericChat(t *testing.T) {
	client, db := testMongo(t)
	_ = client
	ctx := context.Background()
	vllm := newFakeChatModel("vllm", func(n int, req chatmodel.ChatRequest) fakeReply {
		if n == 0 {
			return fakeReply{Calls: []fakeCall{{Name: "search_code", Args: map[string]any{"query": "retry"}}}}
		}
		return fakeReply{Text: "Retries live in client.go."}
	})
	code := &fakeDoer{fn: func(map[string]any) (map[string]any, error) {
		return map[string]any{"results": []any{map[string]any{"id": "client.go", "snippet": "func retry()"}}}, nil
	}}
	cfg := &Config{
		MongoURI: os.Getenv("MONGODB_TEST_URI"), Database: db, ViamAccess: ViamOff,
		SearchComponents: []SearchSource{{Name: "code", Description: "the user's repositories"}},
		ChatModels:       []string{"vllm"},
	}
	res, err := NewComponent(ctx, generic.Named("chat"), cfg, Deps{Search: map[string]Doer{"code": code}, ChatModels: map[string]chatmodel.Service{"vllm": vllm}}, logging.NewTestLogger(t))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Close(ctx)
	st, _ := res.DoCommand(ctx, map[string]any{"command": "status"})
	if tools := st["tools"].([]string); len(tools) != 2 || tools[0] != "search_code" {
		t.Fatalf("tools %v", tools)
	}
	out, err := res.DoCommand(ctx, map[string]any{"command": "chat", "text": "where are retries?"})
	if err != nil || out["reply"] != "Retries live in client.go." {
		t.Fatalf("%v %v", out, err)
	}
	req := vllm.request(0)
	sys := req.Messages[0].Text()
	if !strings.Contains(sys, "personal assistant") {
		t.Fatalf("system: %s", sys)
	}
	if n := len(req.Tools); n != 2 {
		t.Fatalf("model saw %d tools", n)
	}
	if code.lastCmd()["query"] != "retry" {
		t.Fatalf("%v", code.lastCmd())
	}
}

func TestWebPrompt(t *testing.T) {
	if p := (&Config{WebSearch: &agenttools.WebSearch{Provider: "brave", APIKey: "k"}}).defaultPrompt(nil); !strings.Contains(p, "never put names") {
		t.Fatal(p)
	}
}

type calDoer struct{ got map[string]any }

func (d *calDoer) DoCommand(_ context.Context, cmd map[string]any) (map[string]any, error) {
	d.got = cmd
	return map[string]any{"now": "2026-12-18 11:40 EST", "events": []any{map[string]any{"summary": "1:1", "rooms": []any{"A1"}}}}, nil
}

