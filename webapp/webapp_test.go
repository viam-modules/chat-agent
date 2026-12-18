package webapp

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/fstest"

	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/logging"
	rutils "go.viam.com/rdk/utils"
)

func TestValidate(t *testing.T) {
	for _, ok := range []*Config{{}, {Chats: []string{"chat", "chat-work"}, Port: 9000}} {
		if _, _, err := ok.Validate("w"); err != nil {
			t.Errorf("%+v: %v", ok, err)
		}
	}
	for _, bad := range []*Config{{Chats: []string{""}}, {Chats: []string{"a", "a"}}, {Port: 70000}} {
		if _, _, err := bad.Validate("w"); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	if a := (&Config{}).Addr(); a != ":8888" {
		t.Fatal(a)
	}
	if a := (&Config{Host: "127.0.0.1", Port: 9000}).Addr(); a != "127.0.0.1:9000" {
		t.Fatal(a)
	}
}

var page = fstest.MapFS{"index.html": {Data: []byte("<html>chat page</html>")}}

func get(t *testing.T, h http.Handler, path string, auth bool) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest("GET", path, nil)
	if auth {
		req.SetBasicAuth("", "pw")
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func TestHandler(t *testing.T) {
	t.Setenv(rutils.MachineFQDNEnvVar, "box.abc.viam.cloud")
	t.Setenv(rutils.APIKeyIDEnvVar, "kid")
	t.Setenv(rutils.APIKeyEnvVar, "secret")
	h := NewHandler(&Config{Chats: []string{"chat"}}, page, MachineCookies())

	w := get(t, h, "/", false)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "chat page") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	got := map[string]string{}
	for _, c := range w.Result().Cookies() {
		got[c.Name] = c.Value
	}
	if got["host"] != "box.abc.viam.cloud" || got["api-key-id"] != "kid" || got["api-key"] != "secret" {
		t.Fatalf("cookies %v", got)
	}

	w = get(t, h, "/config.json", false)
	var conf struct {
		Title string   `json:"title"`
		Chats []string `json:"chats"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &conf); err != nil || conf.Title != "Chat" || len(conf.Chats) != 1 || conf.Chats[0] != "chat" {
		t.Fatalf("%s %v", w.Body, err)
	}

	// No chats configured: an empty list, so the page probes the machine.
	w = get(t, NewHandler(&Config{}, page, nil), "/config.json", false)
	if strings.TrimSpace(w.Body.String()) != `{"chats":[],"title":"Chat"}` {
		t.Fatal(w.Body.String())
	}
}

func TestMachineCookiesNeedAll(t *testing.T) {
	t.Setenv(rutils.MachineFQDNEnvVar, "box")
	t.Setenv(rutils.APIKeyIDEnvVar, "")
	t.Setenv(rutils.APIKeyEnvVar, "secret")
	if c := MachineCookies(); c != nil {
		t.Fatalf("%v", c)
	}
}

func TestPassword(t *testing.T) {
	t.Setenv(rutils.APIKeyEnvVar, "secret")
	h := NewHandler(&Config{Password: "pw"}, page, []*http.Cookie{{Name: "api-key", Value: "secret"}})
	w := get(t, h, "/", false)
	if w.Code != 401 || len(w.Result().Cookies()) != 0 {
		t.Fatalf("no password: %d, cookies %v", w.Code, w.Result().Cookies())
	}
	if w = get(t, h, "/", true); w.Code != 200 || len(w.Result().Cookies()) != 1 {
		t.Fatalf("with password: %d", w.Code)
	}
}

func TestUnbuiltPlaceholder(t *testing.T) {
	w := get(t, NewHandler(&Config{}, fstest.MapFS{}, nil), "/", false)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "make webapp") {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
}

func TestStartServes(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	ln.Close()
	c, err := Start(generic.Named("web"), &Config{Host: "127.0.0.1", Port: port}, page, logging.NewTestLogger(t))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close(context.Background())
	out, _ := c.DoCommand(context.Background(), nil)
	resp, err := http.Get("http://" + out["addr"].(string) + "/")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !strings.Contains(string(b), "chat page") {
		t.Fatal(string(b))
	}
}
