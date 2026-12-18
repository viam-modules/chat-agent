package agent

import (
	"context"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/viam-modules/chat-agent/agent/fakellm"
	"github.com/viam-modules/chat-agent/agent/store"
)

func TestCleanModelTitle(t *testing.T) {
	for in, want := range map[string]string{
		"Garage lift dimensions":                "Garage lift dimensions",
		"\n\n\"Garage lift dimensions.\"\nmore": "Garage lift dimensions",
		"**Title:** Lisbon offsite dates":       "Lisbon offsite dates",
		"# Tax documents 2026":                  "Tax documents 2026",
		"":                                      "",
		strings.Repeat("word ", 40):             CleanTitle(strings.Repeat("word ", 40)),
	} {
		if got := cleanModelTitle(in); got != want {
			t.Errorf("cleanModelTitle(%q) = %q, want %q", in, got, want)
		}
	}
	if n := len([]rune(CleanTitle(strings.Repeat("x", 200)))); n != maxTitleRunes {
		t.Errorf("CleanTitle length %d", n)
	}
}

// titleServer answers title requests with "Topic <n>" and everything else
// with an echo.
func titleServer(titleCalls *int, mu *sync.Mutex) *fakellm.Server {
	return fakellm.New(func(n int, req fakellm.Request) fakellm.Reply {
		last := fakellm.LastContent(req)
		if strings.Contains(last, "Write a short title") {
			mu.Lock()
			*titleCalls++
			k := *titleCalls
			mu.Unlock()
			if !strings.Contains(last, "[User]\nwhere is my passport") {
				return fakellm.Reply{Text: "missing transcript"}
			}
			return fakellm.Reply{Text: "\"Passport search " + string(rune('0'+k)) + ".\""}
		}
		return fakellm.Reply{Text: "echo " + last}
	})
}

func waitTitle(t *testing.T, s *Session, want string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if s.Info().Title == want {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("title %q, want %q", s.Info().Title, want)
}

func titleFlow(t *testing.T, st store.Store) {
	var mu sync.Mutex
	calls := 0
	srv := titleServer(&calls, &mu)
	defer srv.Close()
	ctx := context.Background()
	cfg := testConfig(srv.URL())
	cfg.AutoTitle = true
	mgr := NewManager(cfg, st)
	defer mgr.Close(ctx)
	c := &Commands{Mgr: mgr}

	s, err := mgr.Create(ctx, CreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Send("where is my passport"); err != nil {
		t.Fatal(err)
	}
	// Placeholder right away, before the model names it.
	if got := s.Info().Title; got != "where is my passport" {
		t.Fatalf("placeholder %q", got)
	}
	_ = s.Wait(ctx)
	waitTitle(t, s, "Passport search 1")
	if src := s.Info().TitleSource; src != store.TitleAuto {
		t.Fatalf("source %q", src)
	}

	// Second turn: no retitle. Third turn: one retitle.
	if _, err := s.Ask(ctx, "check the drawer"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	if s.Info().Title != "Passport search 1" {
		t.Fatalf("retitled too early: %q", s.Info().Title)
	}
	if _, err := s.Ask(ctx, "and the safe"); err != nil {
		t.Fatal(err)
	}
	waitTitle(t, s, "Passport search 2")
	if _, err := s.Ask(ctx, "thanks"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	if s.Info().Title != "Passport search 2" {
		t.Fatalf("retitled again: %q", s.Info().Title)
	}

	// A title the user sets sticks.
	out, _, err := c.Do(ctx, map[string]any{"command": "set_title", "session_id": s.ID(), "title": "  Mine \n"})
	if err != nil {
		t.Fatal(err)
	}
	if sess, _ := out["session"].(map[string]any); sess["title"] != "Mine" || sess["title_source"] != "user" {
		t.Fatalf("set_title returned %v", out)
	}
	for _, q := range []string{"one", "two", "three"} {
		if _, err := s.Ask(ctx, q); err != nil {
			t.Fatal(err)
		}
	}
	time.Sleep(200 * time.Millisecond)
	if s.Info().Title != "Mine" {
		t.Fatalf("user title replaced: %q", s.Info().Title)
	}
	mu.Lock()
	before := calls
	mu.Unlock()

	// It survives a reload from storage.
	if err := mgr.Unload(ctx, s.ID()); err != nil {
		t.Fatal(err)
	}
	s, err = mgr.Get(ctx, s.ID())
	if err != nil {
		t.Fatal(err)
	}
	if info := s.Info(); info.Title != "Mine" || info.TitleSource != store.TitleUser {
		t.Fatalf("after reload: %q %q", info.Title, info.TitleSource)
	}
	if _, err := s.Ask(ctx, "four"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	mu.Lock()
	if calls != before {
		t.Fatalf("title call for a user-named session")
	}
	mu.Unlock()

	// An empty title hands it back to the model, which renames it now.
	if _, _, err := c.Do(ctx, map[string]any{"command": "set_title", "session_id": s.ID(), "title": ""}); err != nil {
		t.Fatal(err)
	}
	waitTitle(t, s, "Passport search 3")
}

func TestAutoTitle(t *testing.T) { titleFlow(t, store.NewMem()) }

func TestCreateTitleIsUsers(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	srv := titleServer(&calls, &mu)
	defer srv.Close()
	ctx := context.Background()
	cfg := testConfig(srv.URL())
	cfg.AutoTitle = true
	mgr := NewManager(cfg, store.NewMem())
	defer mgr.Close(ctx)
	s, _ := mgr.Create(ctx, CreateOptions{Title: "Named"})
	if _, err := s.Ask(ctx, "where is my passport"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	if s.Info().Title != "Named" || calls != 0 {
		t.Fatalf("%q, %d title calls", s.Info().Title, calls)
	}
}

func TestAutoTitleOff(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	srv := titleServer(&calls, &mu)
	defer srv.Close()
	ctx := context.Background()
	mgr := NewManager(testConfig(srv.URL()), store.NewMem())
	defer mgr.Close(ctx)
	s, _ := mgr.Create(ctx, CreateOptions{})
	if _, err := s.Ask(ctx, "where is my passport"); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond)
	if s.Info().Title != "where is my passport" || calls != 0 {
		t.Fatalf("%q, %d title calls", s.Info().Title, calls)
	}
}

func TestAutoTitleMongo(t *testing.T) {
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
	titleFlow(t, st)
}
