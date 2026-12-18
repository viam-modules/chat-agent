package agent

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/viam-modules/chat-agent/agent/fakellm"
	"github.com/viam-modules/chat-agent/agent/llm"
	"github.com/viam-modules/chat-agent/agent/store"
)

func testConfig(url string) Config {
	return Config{
		Models: map[string]ModelConfig{
			"fake": {Provider: "openai", BaseURL: url, Model: "fake-model", ContextWindow: 100000},
		},
		DefaultModel: "fake",
	}
}

// notes is a test workspace: a per-session key/value notebook persisted
// through Checkpoint into a shared "disk" map.
type notes struct {
	mu     sync.Mutex
	data   map[string]string
	dirty  bool
	disk   *sync.Map // session id -> map[string]string
	id     string
	closed bool
}

func (n *notes) Tools() []*Tool {
	return []*Tool{
		{
			Def:      llm.Tool{Name: "note_read", Description: "read a note", Parameters: Object(map[string]any{"key": String("key")}, "key")},
			ReadOnly: true,
			Run: func(_ context.Context, args string) (string, error) {
				var a struct{ Key string }
				if err := llm.ParseArgs(args, &a); err != nil {
					return "", err
				}
				n.mu.Lock()
				defer n.mu.Unlock()
				return n.data[a.Key], nil
			},
		},
		{
			Def: llm.Tool{Name: "note_write", Description: "write a note", Parameters: Object(map[string]any{"key": String("key"), "value": String("value")}, "key", "value")},
			Run: func(_ context.Context, args string) (string, error) {
				var a struct{ Key, Value string }
				if err := llm.ParseArgs(args, &a); err != nil {
					return "", err
				}
				n.mu.Lock()
				defer n.mu.Unlock()
				n.data[a.Key] = a.Value
				n.dirty = true
				return "ok", nil
			},
		},
	}
}

func (n *notes) UpdateExt(ext map[string]any) {
	n.mu.Lock()
	defer n.mu.Unlock()
	ext["notes"] = len(n.data)
}

func (n *notes) Checkpoint() []func(context.Context) error {
	n.mu.Lock()
	defer n.mu.Unlock()
	if !n.dirty {
		return nil
	}
	n.dirty = false
	cp := map[string]string{}
	for k, v := range n.data {
		cp[k] = v
	}
	return []func(context.Context) error{func(context.Context) error { n.disk.Store(n.id, cp); return nil }}
}

func (n *notes) Close(context.Context) error { n.closed = true; return nil }

func notesConfig(url string, disk *sync.Map) Config {
	cfg := testConfig(url)
	cfg.Tools = []*Tool{{
		Def:      llm.Tool{Name: "lookup", Description: "look something up", Parameters: Object(map[string]any{"q": String("query")}, "q")},
		ReadOnly: true,
		Run: func(_ context.Context, args string) (string, error) {
			var a struct{ Q string }
			_ = llm.ParseArgs(args, &a)
			return "found: " + a.Q, nil
		},
	}}
	cfg.AliasTool = func(name, args string) (string, string, bool) {
		if name == "search" {
			return "lookup", args, true
		}
		return "", "", false
	}
	cfg.LoadWorkspace = func(_ context.Context, s *Session) (Workspace, error) {
		data := map[string]string{}
		if v, ok := disk.Load(s.ID()); ok {
			for k, val := range v.(map[string]string) {
				data[k] = val
			}
		}
		return &notes{data: data, disk: disk, id: s.ID()}, nil
	}
	return cfg
}

func script(n int, req fakellm.Request) fakellm.Reply {
	switch n {
	case 0:
		return fakellm.Reply{Text: "Looking.", Calls: []fakellm.Call{
			{Name: "search", Args: map[string]any{"q": "dentist"}},
			{Name: "note_read", Args: map[string]any{"key": "seed"}},
		}}
	case 1:
		return fakellm.Reply{Calls: []fakellm.Call{
			{Name: "note_write", Args: map[string]any{"key": "dentist", "value": "Tuesday"}},
		}}
	default:
		return fakellm.Reply{Text: "Your dentist is on Tuesday."}
	}
}

func runTurn(t *testing.T, s *Session, text string) {
	t.Helper()
	if err := s.Send(text); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := s.Wait(ctx); err != nil {
		t.Fatal(err)
	}
}

func agentFlow(t *testing.T, st store.Store) {
	srv := fakellm.New(script)
	defer srv.Close()
	ctx := context.Background()
	disk := &sync.Map{}
	mgr := NewManager(notesConfig(srv.URL(), disk), st)
	var ws *notes
	s, err := mgr.Create(ctx, CreateOptions{
		Title: "t", Owner: "alice", Instructions: "The user is Alice.",
		Ext: map[string]any{"kind": "test"},
		Workspace: func(s *Session) (Workspace, error) {
			ws = &notes{data: map[string]string{"seed": "planted"}, dirty: true, disk: disk, id: s.ID()}
			return ws, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	runTurn(t, s, "when is my dentist?")
	info := s.Info()
	if info.Status != StatusIdle || info.Error != "" {
		t.Fatalf("status %s %s", info.Status, info.Error)
	}
	if info.Ext["notes"] != 2 || info.Ext["kind"] != "test" {
		t.Fatalf("ext %+v", info.Ext)
	}
	// 1 user + assistant + 2 tool + assistant + 1 tool + final assistant
	msgs := s.Messages()
	if len(msgs) != 7 || msgs[6].Content != "Your dentist is on Tuesday." {
		t.Fatalf("messages %d %+v", len(msgs), msgs)
	}
	if msgs[2].Content != "found: dentist" || msgs[3].Content != "planted" {
		t.Fatalf("tool results %+v %+v", msgs[2], msgs[3])
	}
	sys0 := srv.Requests[0]["messages"].([]any)[0].(map[string]any)["content"].(string)
	sys2 := srv.Requests[2]["messages"].([]any)[0].(map[string]any)["content"].(string)
	if !strings.HasPrefix(sys0, DefaultSystemPrompt) || !strings.Contains(sys0, "# Context\n\nThe user is Alice.") || sys0 != sys2 {
		t.Fatalf("system prompt %q", sys0)
	}
	if tools := srv.Requests[0]["tools"].([]any); len(tools) != 3 {
		t.Fatalf("tools %d", len(tools))
	}
	if got, _ := s.Ask(ctx, "and again?"); got != "Your dentist is on Tuesday." {
		t.Fatalf("ask %q", got)
	}

	// Reload in a fresh manager: conversation, header, and workspace return.
	if err := mgr.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if !ws.closed {
		t.Fatal("workspace not closed")
	}
	mgr2 := NewManager(notesConfig(srv.URL(), disk), st)
	defer mgr2.Close(ctx)
	r, err := mgr2.Get(ctx, s.ID())
	if err != nil {
		t.Fatal(err)
	}
	if r.Workspace().(*notes).data["dentist"] != "Tuesday" {
		t.Fatalf("workspace not restored: %+v", r.Workspace())
	}
	if len(r.Messages()) != 9 || r.Info().Owner != "alice" {
		t.Fatalf("reloaded msgs %d", len(r.Messages()))
	}
	var kind string
	if ok, err := r.Info().DecodeExt("kind", &kind); !ok || err != nil || kind != "test" {
		t.Fatalf("ext kind %q %v %v", kind, ok, err)
	}
	ev, err := r.Events(ctx, 0, 0, 0)
	if err != nil || int64(len(ev.Events)) != ev.LastSeq {
		t.Fatalf("reloaded events %d/%d %v", len(ev.Events), ev.LastSeq, err)
	}
	list, err := mgr2.List(ctx, store.ListFilter{Owner: "alice"})
	if err != nil || len(list) != 1 {
		t.Fatalf("list %v %v", list, err)
	}
	if err := mgr2.Delete(ctx, s.ID()); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr2.Get(ctx, s.ID()); err == nil {
		t.Fatal("deleted session still loads")
	}
}

func TestAgentFlowMem(t *testing.T) { agentFlow(t, store.NewMem()) }

func TestAgentFlowMongo(t *testing.T) {
	uri := os.Getenv("MONGODB_TEST_URI")
	if uri == "" {
		if os.Getenv("CI") != "" {
			t.Fatal("MONGODB_TEST_URI must be set in CI")
		}
		t.Skip("set MONGODB_TEST_URI=mongodb://localhost:27017 to run")
	}
	ctx := context.Background()
	st, err := store.OpenMongo(ctx, uri, store.MongoOptions{Database: "agent_test_" + NewID(), Prefix: "chat_"})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = st.Database().Drop(ctx)
		_ = st.Close(ctx)
	}()
	agentFlow(t, st)
}

func TestNoTools(t *testing.T) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		return fakellm.Reply{Text: "hi " + fakellm.LastContent(req)}
	})
	defer srv.Close()
	ctx := context.Background()
	mgr := NewManager(testConfig(srv.URL()), store.NewMem())
	defer mgr.Close(ctx)
	s, err := mgr.Create(ctx, CreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Ask(ctx, "there"); err != nil || got != "hi there" {
		t.Fatalf("%q %v", got, err)
	}
	if _, ok := srv.Requests[0]["tools"]; ok {
		t.Fatal("tools sent with no tools configured")
	}
}

func TestQueuedMessageAndCancel(t *testing.T) {
	release := make(chan struct{})
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		if n == 0 {
			<-release
			return fakellm.Reply{Calls: []fakellm.Call{{Name: "lookup", Args: map[string]any{"q": "x"}}}}
		}
		return fakellm.Reply{Text: "saw: " + fakellm.LastContent(req)}
	})
	defer srv.Close()
	ctx := context.Background()
	mgr := NewManager(notesConfig(srv.URL(), &sync.Map{}), store.NewMem())
	defer mgr.Close(ctx)
	s, _ := mgr.Create(ctx, CreateOptions{})
	if err := s.Send("first"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(100 * time.Millisecond)
	if err := s.Send("second"); err != nil {
		t.Fatal(err)
	}
	close(release)
	wctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	_ = s.Wait(wctx)
	msgs := s.Messages()
	// user, assistant(call), tool, user(second), assistant
	if len(msgs) != 5 || msgs[3].Content != "second" || msgs[4].Content != "saw: second" {
		t.Fatalf("%+v", msgs)
	}

	block := make(chan struct{})
	srv.Script = func(n int, req fakellm.Request) fakellm.Reply { <-block; return fakellm.Reply{Text: "late"} }
	_ = s.Send("third")
	time.Sleep(100 * time.Millisecond)
	s.Cancel()
	_ = s.Wait(wctx)
	close(block)
	if st := s.Info().Status; st != StatusCancelled {
		t.Fatalf("status %s", st)
	}
}

func TestCompaction(t *testing.T) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		if len(req.Tools) == 0 {
			return fakellm.Reply{Text: "SUMMARY: user asked things"}
		}
		b, _ := json.Marshal(req.Messages)
		return fakellm.Reply{Text: strings.Repeat("words ", 200), PromptTokens: len(b) / 4}
	})
	defer srv.Close()
	cfg := notesConfig(srv.URL(), &sync.Map{})
	cfg.Models["fake"] = ModelConfig{Provider: "openai", BaseURL: srv.URL(), Model: "m", ContextWindow: 3000, MaxTokens: 500}
	ctx := context.Background()
	mgr := NewManager(cfg, store.NewMem())
	defer mgr.Close(ctx)
	s, _ := mgr.Create(ctx, CreateOptions{})
	for i := 0; i < 12; i++ {
		runTurn(t, s, strings.Repeat("please do the thing ", 40))
	}
	info := s.Info()
	if info.Summary == "" || info.CompactedThrough == 0 {
		t.Fatalf("never compacted: %+v", info)
	}
	last := srv.Requests[len(srv.Requests)-1]["messages"].([]any)
	first := last[1].(map[string]any)["content"].(string)
	if !strings.Contains(first, "SUMMARY: user asked things") {
		t.Fatalf("summary not in context: %.200s", first)
	}
	if len(last) > len(s.Messages()) {
		t.Fatal("context not reduced")
	}
}

func TestRepairHistory(t *testing.T) {
	in := []llm.Message{
		{Role: llm.RoleUser, Content: "x"},
		{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{ID: "1", Name: "a"}, {ID: "2", Name: "b"}}},
		{Role: llm.RoleTool, ToolCallID: "1", Content: "ok"},
	}
	out := RepairHistory(in)
	if len(out) != 4 || out[3].ToolCallID != "2" {
		t.Fatalf("%+v", out)
	}
}

func TestResolveModel(t *testing.T) {
	c := Config{OpenRouterAPIKey: "k", OpenRouterHeaders: map[string]string{"X-Title": "mine"}}
	m, err := c.ResolveModel("anthropic/claude-sonnet-4.5")
	if err != nil || m.Config.Provider != "openrouter" || !m.Client.(*llm.OpenAI).PromptCache || m.Client.(*llm.OpenAI).Headers["X-Title"] != "mine" {
		t.Fatalf("%+v %v", m, err)
	}
	m, err = c.ResolveModel("ollama:qwen2.5-coder:7b")
	if err != nil || m.Config.Model != "qwen2.5-coder:7b" || m.Config.ContextWindow != 32768 {
		t.Fatalf("%+v %v", m, err)
	}
	c.Models = map[string]ModelConfig{"t": {Provider: "openai", BaseURL: "http://10.0.0.5:8000/v1", ToolMode: "text"}}
	m, err = c.ResolveModel("t")
	if err != nil {
		t.Fatal(err)
	}
	if tt, ok := m.Client.(*llm.TextTools); !ok || !tt.Inner.(*llm.OpenAI).Local {
		t.Fatalf("%T", m.Client)
	}
	if _, err := (&Config{}).ResolveModel("x/y"); err == nil {
		t.Fatal("no key accepted")
	}
}

func TestSessionJSONExt(t *testing.T) {
	s := store.Session{ID: "a", Model: "m", Ext: map[string]any{"repo": map[string]any{"url": "u"}, "files": 3}, Instructions: "secret"}
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), "secret") || !strings.Contains(string(b), `"files":3`) || !strings.Contains(string(b), `"repo":{"url":"u"}`) {
		t.Fatalf("%s", b)
	}
	var back store.Session
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	var repo struct {
		URL string `bson:"url"`
	}
	if back.ID != "a" || back.Ext["files"] != float64(3) {
		t.Fatalf("%+v", back)
	}
	if ok, err := back.DecodeExt("repo", &repo); !ok || err != nil || repo.URL != "u" {
		t.Fatalf("%+v %v", repo, err)
	}
}

func TestCommandsAndIdleUnload(t *testing.T) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		return fakellm.Reply{Text: "echo " + fakellm.LastContent(req)}
	})
	defer srv.Close()
	ctx := context.Background()
	mgr := NewManager(testConfig(srv.URL()), store.NewMem())
	defer mgr.Close(ctx)
	c := &Commands{Mgr: mgr, Extra: func(*Session) map[string]any { return map[string]any{"extra": 1} }}
	out, ok, err := c.Do(ctx, map[string]any{"command": "create_session", "owner": "alice", "title": "x"})
	if !ok || err != nil {
		t.Fatal(ok, err)
	}
	id := out["session"].(map[string]any)["id"].(string)
	out, _, err = c.Do(ctx, map[string]any{"command": "ask", "session_id": id, "text": "hello"})
	if err != nil || out["reply"] != "echo hello" || out["extra"] != float64(1) {
		t.Fatalf("%v %v", out, err)
	}
	out, _, err = c.Do(ctx, map[string]any{"command": "events", "session_id": id})
	if err != nil || len(out["events"].([]any)) == 0 {
		t.Fatalf("%v %v", out, err)
	}
	out, _, err = c.Do(ctx, map[string]any{"command": "list_sessions", "owner": "alice"})
	if err != nil || len(out["sessions"].([]any)) != 1 {
		t.Fatalf("%v %v", out, err)
	}
	if _, ok, _ := c.Do(ctx, map[string]any{"command": "commit"}); ok {
		t.Fatal("unknown verb handled")
	}
	mgr.UnloadIdle(ctx, time.Hour)
	if len(mgr.Loaded()) != 1 {
		t.Fatal("unloaded a fresh session")
	}
	time.Sleep(5 * time.Millisecond)
	mgr.UnloadIdle(ctx, time.Millisecond)
	if len(mgr.Loaded()) != 0 {
		t.Fatal("idle session not unloaded")
	}
	out, _, err = c.Do(ctx, map[string]any{"command": "get_session", "session_id": id, "messages": true})
	if err != nil || len(out["messages"].([]any)) != 2 {
		t.Fatalf("reload %v %v", out, err)
	}
}

func TestClipUTF8(t *testing.T) {
	s := "abééécd" // é is 2 bytes
	for n := 0; n < len(s); n++ {
		if c := Clip(s, n); !utf8.ValidString(c) {
			t.Fatalf("Clip(%d) = %q", n, c)
		}
		if c := TruncateMiddle(s+s+s, n+1); !utf8.ValidString(c) {
			t.Fatalf("TruncateMiddle(%d) = %q", n+1, c)
		}
	}
}
