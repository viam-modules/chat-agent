package searxng

import (
	"context"
	"os"
	"testing"
	"time"

	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
)

func TestSettings(t *testing.T) {
	c := (&Config{Settings: map[string]any{"search": map[string]any{"safe_search": 1}, "engines": []any{"x"}}}).withDefaults()
	s := c.settings("k")
	search := s["search"].(map[string]any)
	if search["safe_search"] != 1 || search["formats"] == nil || s["engines"] == nil {
		t.Fatalf("%v", s)
	}
	srv := s["server"].(map[string]any)
	if srv["port"] != DefaultPort || srv["bind_address"] != "127.0.0.1" || srv["secret_key"] != "k" || srv["limiter"] != false {
		t.Fatalf("%v", srv)
	}
	if c.URL() != "http://127.0.0.1:8890" {
		t.Fatal(c.URL())
	}
	if _, _, err := (&Config{Port: -1}).Validate("s"); err == nil {
		t.Fatal("bad port accepted")
	}
}

func TestSecretKeyStable(t *testing.T) {
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	a, err := secretKey()
	if err != nil || len(a) < 32 {
		t.Fatal(a, err)
	}
	if b, _ := secretKey(); a != b {
		t.Fatal("secret changed")
	}
}

// TestInstallAndRun installs SearXNG for real (network, ~30s). Set
// SEARXNG_INTEGRATION=1 to run it.
func TestInstallAndRun(t *testing.T) {
	if os.Getenv("SEARXNG_INTEGRATION") == "" {
		t.Skip("set SEARXNG_INTEGRATION=1")
	}
	t.Setenv("VIAM_MODULE_DATA", t.TempDir())
	conf := resource.Config{Name: "searxng", API: generic.API, Model: Model, ConvertedAttributes: &Config{Port: 18890}}
	r, err := newComponent(context.Background(), nil, conf, logging.NewTestLogger(t))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close(context.Background())
	ctx := context.Background()
	for deadline := time.Now().Add(5 * time.Minute); ; time.Sleep(time.Second) {
		st, _ := r.DoCommand(ctx, map[string]any{"command": "status"})
		if st["ready"] == true {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never ready: %v", st)
		}
	}
	out, err := r.DoCommand(ctx, map[string]any{"command": "search", "query": "bronx zoo"})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := out["results"]; !ok {
		t.Fatalf("%v", out)
	}
}
