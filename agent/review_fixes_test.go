package agent

import (
	"context"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/viam-modules/chat-agent/agent/fakellm"
	"github.com/viam-modules/chat-agent/agent/store"
)

func TestCompactionKeepsHistoryOnEmptySummary(t *testing.T) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		if len(req.Tools) == 0 {
			return fakellm.Reply{Text: ""} // the summarizer thought and said nothing
		}
		return fakellm.Reply{Text: strings.Repeat("words ", 200)}
	})
	defer srv.Close()
	cfg := notesConfig(srv.URL(), &sync.Map{})
	cfg.Models["fake"] = ModelConfig{Provider: "openai", BaseURL: srv.URL(), Model: "m", ContextWindow: 3000, MaxTokens: 500}
	ctx := context.Background()
	mgr := NewManager(cfg, store.NewMem())
	defer mgr.Close(ctx)
	s, _ := mgr.Create(ctx, CreateOptions{})
	for i := 0; i < 6; i++ {
		runTurn(t, s, strings.Repeat("please do the thing ", 40))
	}
	if info := s.Info(); info.CompactedThrough != 0 || info.Summary != "" {
		t.Fatalf("compacted with an empty summary: %+v", info)
	}
}

func TestOnlyListedModels(t *testing.T) {
	c := Config{Models: map[string]ModelConfig{"vllm": {Client: nil, Provider: "openai", BaseURL: "http://x/v1"}}, OnlyListedModels: true}
	if _, err := c.ResolveModel("vllm"); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"ollama:qwen", "local:qwen", "x/y"} {
		if _, err := c.ResolveModel(n); err == nil || !strings.Contains(err.Error(), "available: vllm") {
			t.Fatalf("%s: %v", n, err)
		}
	}
}

func TestTruncateKeepsUTF8(t *testing.T) {
	s := strings.Repeat("héllo wörld ✓ ", 500)
	for _, n := range []int{1, 7, 100, 1001, 3333} {
		if out := TruncateMiddle(s, n); !utf8.ValidString(out) {
			t.Fatalf("TruncateMiddle(%d) broke UTF-8", n)
		}
		if out := Clip(s, n); !utf8.ValidString(out) || len(out) > n+len("…") {
			t.Fatalf("Clip(%d) = %d bytes, valid %v", n, len(out), utf8.ValidString(out))
		}
	}
}
