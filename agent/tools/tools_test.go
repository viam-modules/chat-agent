package tools

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/viam-modules/chat-agent/agent"
)

func toolMap(ts []*agent.Tool) map[string]*agent.Tool {
	m := map[string]*agent.Tool{}
	for _, t := range ts {
		m[t.Def.Name] = t
	}
	return m
}

func testMCPServer(t *testing.T) string {
	t.Helper()
	srv := mcp.NewServer(&mcp.Implementation{Name: "code", Version: "1"}, nil)
	type grepIn struct {
		Pattern string `json:"pattern" jsonschema:"regexp to find"`
	}
	mcp.AddTool(srv, &mcp.Tool{Name: "grep", Description: "Search the code", Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true}},
		func(ctx context.Context, req *mcp.CallToolRequest, in grepIn) (*mcp.CallToolResult, any, error) {
			if in.Pattern == "bad" {
				return &mcp.CallToolResult{IsError: true, Content: []mcp.Content{&mcp.TextContent{Text: "bad pattern"}}}, nil, nil
			}
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "main.go:3: " + in.Pattern}}}, nil, nil
		})
	mcp.AddTool(srv, &mcp.Tool{Name: "write.file"}, func(ctx context.Context, req *mcp.CallToolRequest, in struct{}) (*mcp.CallToolResult, any, error) {
		return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "ok"}}}, nil, nil
	})
	hs := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return srv }, nil))
	t.Cleanup(hs.Close)
	return hs.URL
}

func TestMCPTools(t *testing.T) {
	url := testMCPServer(t)
	ctx := context.Background()
	conn, err := ConnectMCP(ctx, MCPServer{Name: "code", URL: url})
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	tools := toolMap(conn.Tools())
	grep, wf := tools["code__grep"], tools["code__write_file"]
	if grep == nil || wf == nil || !grep.ReadOnly || wf.ReadOnly || !strings.Contains(grep.Def.Description, "Search the code") {
		t.Fatalf("%v", tools)
	}
	if props, _ := grep.Def.Parameters["properties"].(map[string]any); props["pattern"] == nil {
		t.Fatalf("schema %v", grep.Def.Parameters)
	}
	out, err := grep.Run(ctx, `{"pattern":"Foo"}`)
	if err != nil || out != "main.go:3: Foo" {
		t.Fatalf("%q %v", out, err)
	}
	if _, err := grep.Run(ctx, `{"pattern":"bad"}`); err == nil || err.Error() != "bad pattern" {
		t.Fatalf("tool error: %v", err)
	}

	only, err := ConnectMCP(ctx, MCPServer{Name: "code", URL: url, Tools: []string{"grep"}})
	if err != nil {
		t.Fatal(err)
	}
	defer only.Close()
	if len(only.Tools()) != 1 {
		t.Fatalf("tools filter: %d", len(only.Tools()))
	}

	got, errs := ConnectAll(ctx, []MCPServer{{Name: "code", URL: url}, {Name: "dead", Command: "/nonexistent/mcp"}})
	defer func() {
		for _, c := range got {
			c.Close()
		}
	}()
	if len(got) != 1 || errs["dead"] == nil {
		t.Fatalf("%d %v", len(got), errs)
	}
}

func TestWebTools(t *testing.T) {
	ctx := context.Background()
	searx := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/search" || r.URL.Query().Get("format") != "json" {
			http.Error(w, "bad", 400)
			return
		}
		_, _ = w.Write([]byte(`{"results":[{"title":"Bronx Zoo Holiday Lights","url":"https://bronxzoo.com/lights","content":"Nightly   through Jan 4","publishedDate":"2026-11-20"},{"title":"b","url":"https://b"}]}`))
	}))
	defer searx.Close()
	page := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(`<html><style>x{}</style><p>Open 5&ndash;10pm</p></html>`))
	}))
	defer page.Close()

	web := &Web{Cfg: WebSearch{Provider: "searxng", URL: searx.URL}, Fetch: http.DefaultClient}
	tools := toolMap(web.Tools())
	out, err := tools["web_search"].Run(ctx, `{"query":"kids nyc","limit":1}`)
	if err != nil || out != "1. Bronx Zoo Holiday Lights\n   https://bronxzoo.com/lights\n   2026-11-20\n   Nightly through Jan 4" {
		t.Fatalf("%q %v", out, err)
	}
	out, err = tools["fetch_page"].Run(ctx, `{"url":"`+page.URL+`"}`)
	if err != nil || !strings.Contains(out, "Open 5") || strings.Contains(out, "x{}") {
		t.Fatalf("%q %v", out, err)
	}
	// The default fetch client won't reach local services.
	def := toolMap((&Web{Cfg: WebSearch{Provider: "searxng", URL: searx.URL}}).Tools())
	if _, err := def["fetch_page"].Run(ctx, `{"url":"`+page.URL+`"}`); err == nil || !strings.Contains(err.Error(), "public") {
		t.Fatalf("fetched a local URL: %v", err)
	}

	brave := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Subscription-Token") != "k" {
			http.Error(w, "no key", 401)
			return
		}
		_, _ = w.Write([]byte(`{"web":{"results":[{"title":"Intrepid","url":"https://intrepid.org","description":"<strong>Kids</strong> love it"}]}}`))
	}))
	defer brave.Close()
	bt := toolMap((&Web{Cfg: WebSearch{Provider: "brave", APIKey: "k", NoFetch: true}, BraveURL: brave.URL}).Tools())
	if _, ok := bt["fetch_page"]; ok {
		t.Fatal("no_fetch ignored")
	}
	out, err = bt["web_search"].Run(ctx, `{"query":"museum"}`)
	if err != nil || !strings.Contains(out, "Intrepid") || !strings.Contains(out, "Kids love it") {
		t.Fatalf("%q %v", out, err)
	}

	for _, bad := range []*WebSearch{{Provider: "google"}, {Provider: "searxng", URL: "ftp://x"}, {Provider: "brave"}} {
		if bad.Validate() == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestValidateMCP(t *testing.T) {
	for _, ok := range []MCPServer{
		{Name: "fs", Command: "mcp-fs"},
		{Name: "local", URL: "http://localhost:3000/mcp"},
		{Name: "lan", URL: "http://192.168.1.5/mcp"},
		{Name: "ts", URL: "http://box.tail1234.ts.net/mcp"},
		{Name: "remote", URL: "https://mcp.example.com/mcp", AllowRemote: true},
	} {
		if err := ok.Validate(); err != nil {
			t.Errorf("%+v: %v", ok, err)
		}
	}
	for _, bad := range []MCPServer{
		{Name: "x"},
		{Name: "x", Command: "a", URL: "http://localhost"},
		{Name: "x", URL: "https://mcp.example.com/mcp"},
	} {
		if bad.Validate() == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestHTMLToText(t *testing.T) {
	if got := HTMLToText("<p>Hi&nbsp;there</p><style>x{}</style><div>Second</div>"); !strings.Contains(got, "Hi") || !strings.Contains(got, "Second") || strings.Contains(got, "x{}") {
		t.Fatal(got)
	}
}
