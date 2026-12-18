package agent

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/viam-modules/chat-agent/agent/fakellm"
	"github.com/viam-modules/chat-agent/agent/store"
)

func deleteFlow(t *testing.T, st store.Store) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		switch last := fakellm.LastContent(req); last {
		case "write secret":
			return fakellm.Reply{Text: "Writing.", Calls: []fakellm.Call{{Name: "note_write", Args: map[string]any{"key": "k", "value": "secret"}}}}
		case "ok":
			return fakellm.Reply{Text: "Saved the secret."}
		default:
			return fakellm.Reply{Text: "echo " + last}
		}
	})
	defer srv.Close()
	ctx := context.Background()
	mgr := NewManager(notesConfig(srv.URL(), &sync.Map{}), st)
	defer mgr.Close(ctx)
	c := &Commands{Mgr: mgr}
	s, err := mgr.Create(ctx, CreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{"hello", "write secret", "bye"} {
		if _, err := s.Ask(ctx, q); err != nil {
			t.Fatal(err)
		}
	}
	// hello, echo, write secret, assistant(call), tool, saved, bye, echo
	if n := len(s.Messages()); n != 8 {
		t.Fatalf("%d messages", n)
	}
	if _, _, err := c.Do(ctx, map[string]any{"command": "delete_turn", "session_id": s.ID(), "index": 1.0}); err == nil {
		t.Fatal("deleted from an assistant message")
	}
	out, _, err := c.Do(ctx, map[string]any{"command": "delete_turn", "session_id": s.ID(), "index": 2.0})
	if err != nil || out["removed"] != 4 {
		t.Fatalf("%v %v", out, err)
	}

	check := func(where string) {
		msgs, err := st.LoadMessages(ctx, s.ID())
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, m := range msgs {
			got = append(got, m.Content)
		}
		if strings.Join(got, "|") != "hello|echo hello|bye|echo bye" {
			t.Fatalf("%s: stored %q", where, got)
		}
		evs, err := st.ReadEvents(ctx, s.ID(), 0, 0)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(evs)
		if strings.Contains(string(b), "secret") {
			t.Fatalf("%s: events still mention the deleted turn: %s", where, b)
		}
		if !strings.Contains(string(b), "echo bye") {
			t.Fatalf("%s: other events deleted too: %s", where, b)
		}
	}
	check("after delete")
	if err := mgr.Unload(ctx, s.ID()); err != nil {
		t.Fatal(err)
	}
	s, err = mgr.Get(ctx, s.ID())
	if err != nil {
		t.Fatal(err)
	}
	if n := len(s.Messages()); n != 4 || s.Info().Messages != 4 {
		t.Fatalf("reloaded %d messages", n)
	}
	// The conversation goes on after the deletion.
	if r, err := s.Ask(ctx, "again"); err != nil || r != "echo again" {
		t.Fatalf("%q %v", r, err)
	}
	// Deleting the last turn.
	if _, err := s.DeleteTurn(ctx, 4); err != nil {
		t.Fatal(err)
	}
	if err := s.Flush(ctx); err != nil {
		t.Fatal(err)
	}
	check("after deleting the last turn")
}

func TestDeleteTurnMem(t *testing.T) { deleteFlow(t, store.NewMem()) }

func TestDeleteTurnMongo(t *testing.T) {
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
	deleteFlow(t, st)
}

func TestDeleteTurnDropsSummary(t *testing.T) {
	srv := fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		if len(req.Tools) == 0 {
			return fakellm.Reply{Text: "SUMMARY"}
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
	if info.CompactedThrough == 0 {
		t.Fatal("never compacted")
	}
	// A turn after the summarized part keeps the summary.
	last := len(s.Messages()) - 2
	if _, err := s.DeleteTurn(ctx, last); err != nil {
		t.Fatal(err)
	}
	if got := s.Info(); got.Summary == "" || got.CompactedThrough != info.CompactedThrough {
		t.Fatalf("summary changed: %+v", got)
	}
	// A summarized turn drops it.
	if _, err := s.DeleteTurn(ctx, 0); err != nil {
		t.Fatal(err)
	}
	if got := s.Info(); got.Summary != "" || got.CompactedThrough != 0 {
		t.Fatalf("summary kept: %+v", got)
	}
}
