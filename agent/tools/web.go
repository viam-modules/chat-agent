// Package tools holds agent tools that are not tied to one program: web
// search and page fetch, and the tools of MCP servers.
package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"syscall"
	"time"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
)

// WebSearch configures the web_search and fetch_page tools. Query text
// leaves the user's network, so the prompt tells the model never to put
// private content into it.
type WebSearch struct {
	// Provider is "searxng" (a self-hosted SearXNG instance at URL, with
	// the JSON format enabled; default http://127.0.0.1:8890, where
	// viam:chat-agent:searxng runs it) or "brave" (Brave Search API, APIKey).
	Provider string `json:"provider"`
	URL      string `json:"url,omitempty"`
	APIKey   string `json:"api_key,omitempty"`
	// NoFetch leaves out fetch_page.
	NoFetch bool `json:"no_fetch,omitempty"`
}

// Validate checks the provider settings.
func (w *WebSearch) Validate() error {
	switch w.Provider {
	case "searxng":
		if w.URL == "" {
			return nil
		}
		if u, err := url.Parse(w.URL); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return fmt.Errorf("searxng url %q must be an http(s) URL", w.URL)
		}
	case "brave":
		if w.APIKey == "" {
			return errors.New("brave needs api_key")
		}
	default:
		return errors.New(`provider must be "searxng" or "brave"`)
	}
	return nil
}

type webResult struct {
	Title, URL, Snippet, Date string
}

// Web holds the web tools' state.
type Web struct {
	Cfg WebSearch
	// HTTP is the client for searches (default: 20s timeout).
	HTTP *http.Client
	// Fetch is the client for fetch_page; by default it refuses private
	// and loopback addresses so the model can't reach local services.
	Fetch *http.Client
	// BraveURL overrides the Brave endpoint (tests).
	BraveURL string
	// UserAgent is sent by fetch_page (default "Mozilla/5.0 (compatible; chat-agent)").
	UserAgent string
}

func (w *Web) httpClient() *http.Client {
	if w.HTTP != nil {
		return w.HTTP
	}
	return &http.Client{Timeout: 20 * time.Second}
}

// PublicOnlyClient returns a client that refuses connections to loopback, private, and
// link-local addresses, after DNS resolution and on every redirect.
func PublicOnlyClient() *http.Client {
	d := &net.Dialer{
		Timeout: 10 * time.Second,
		Control: func(_, address string, _ syscall.RawConn) error {
			host, _, err := net.SplitHostPort(address)
			if err != nil {
				return err
			}
			ip := net.ParseIP(host)
			if ip == nil || ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsUnspecified() || IsPrivateHost(host) {
				return fmt.Errorf("fetch_page only reaches public sites, not %s", host)
			}
			return nil
		},
	}
	tr := http.DefaultTransport.(*http.Transport).Clone()
	tr.DialContext = d.DialContext
	tr.Proxy = nil
	return &http.Client{Timeout: 30 * time.Second, Transport: tr}
}

func (w *Web) search(ctx context.Context, q string, n int) ([]webResult, error) {
	switch w.Cfg.Provider {
	case "searxng":
		base := w.Cfg.URL
		if base == "" {
			base = "http://127.0.0.1:8890"
		}
		u := strings.TrimRight(base, "/") + "/search?" + url.Values{"q": {q}, "format": {"json"}}.Encode()
		var body struct {
			Results []struct {
				Title         string `json:"title"`
				URL           string `json:"url"`
				Content       string `json:"content"`
				PublishedDate string `json:"publishedDate"`
			} `json:"results"`
		}
		if err := w.getJSON(ctx, u, nil, &body); err != nil {
			return nil, err
		}
		var out []webResult
		for _, r := range body.Results {
			out = append(out, webResult{r.Title, r.URL, r.Content, r.PublishedDate})
		}
		return out[:min(n, len(out))], nil
	case "brave":
		base := w.BraveURL
		if base == "" {
			base = "https://api.search.brave.com/res/v1/web/search"
		}
		u := base + "?" + url.Values{"q": {q}, "count": {fmt.Sprint(min(n, 20))}}.Encode()
		var body struct {
			Web struct {
				Results []struct {
					Title       string `json:"title"`
					URL         string `json:"url"`
					Description string `json:"description"`
					Age         string `json:"age"`
				} `json:"results"`
			} `json:"web"`
		}
		if err := w.getJSON(ctx, u, map[string]string{"X-Subscription-Token": w.Cfg.APIKey, "Accept": "application/json"}, &body); err != nil {
			return nil, err
		}
		var out []webResult
		for _, r := range body.Web.Results {
			out = append(out, webResult{r.Title, r.URL, HTMLToText(r.Description), r.Age})
		}
		return out[:min(n, len(out))], nil
	}
	return nil, fmt.Errorf("unknown provider %q", w.Cfg.Provider)
}

func (w *Web) getJSON(ctx context.Context, u string, headers map[string]string, v any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return err
	}
	for k, val := range headers {
		req.Header.Set(k, val)
	}
	resp, err := w.httpClient().Do(req)
	if err != nil {
		return fmt.Errorf("web search: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 500))
		return fmt.Errorf("web search: %s %s", resp.Status, strings.TrimSpace(string(b)))
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(v)
}

// Tools returns web_search and, unless turned off, fetch_page.
func (w *Web) Tools() []*agent.Tool {
	tools := []*agent.Tool{{
		Def: llm.Tool{
			Name: "web_search",
			Description: "Search the public web for current information (events, places, prices, news, facts). " +
				"The query leaves the user's network: never put private details from email or other tools into it.",
			Parameters: agent.Object(map[string]any{
				"query": agent.String("search terms"),
				"limit": agent.Integer("max results (default 8, max 20)"),
			}, "query"),
		},
		ReadOnly: true,
		Run: func(ctx context.Context, args string) (string, error) {
			var a struct {
				Query string `json:"query"`
				Limit int    `json:"limit"`
			}
			if err := llm.ParseArgs(args, &a); err != nil {
				return "", err
			}
			if strings.TrimSpace(a.Query) == "" {
				return "", errors.New("query is required")
			}
			if a.Limit <= 0 {
				a.Limit = 8
			}
			res, err := w.search(ctx, a.Query, min(a.Limit, 20))
			if err != nil {
				return "", err
			}
			if len(res) == 0 {
				return "No results.", nil
			}
			var b strings.Builder
			for i, r := range res {
				fmt.Fprintf(&b, "%d. %s\n   %s\n", i+1, r.Title, r.URL)
				if r.Date != "" {
					fmt.Fprintf(&b, "   %s\n", r.Date)
				}
				if s := strings.Join(strings.Fields(r.Snippet), " "); s != "" {
					fmt.Fprintf(&b, "   %s\n", s)
				}
			}
			return strings.TrimRight(b.String(), "\n"), nil
		},
	}}
	if w.Cfg.NoFetch {
		return tools
	}
	fetch := w.Fetch
	if fetch == nil {
		fetch = PublicOnlyClient()
	}
	tools = append(tools, &agent.Tool{
		Def: llm.Tool{
			Name:        "fetch_page",
			Description: "Fetch a public web page (e.g. a web_search result) and return its text. Don't put private details in the URL.",
			Parameters:  agent.Object(map[string]any{"url": agent.String("http(s) URL")}, "url"),
		},
		ReadOnly: true,
		Run: func(ctx context.Context, args string) (string, error) {
			var a struct {
				URL string `json:"url"`
			}
			if err := llm.ParseArgs(args, &a); err != nil {
				return "", err
			}
			u, err := url.Parse(a.URL)
			if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
				return "", errors.New("url must be an http(s) URL")
			}
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
			if err != nil {
				return "", err
			}
			ua := w.UserAgent
			if ua == "" {
				ua = "Mozilla/5.0 (compatible; chat-agent)"
			}
			req.Header.Set("User-Agent", ua)
			resp, err := fetch.Do(req)
			if err != nil {
				return "", err
			}
			defer resp.Body.Close()
			if resp.StatusCode/100 != 2 {
				return "", fmt.Errorf("%s", resp.Status)
			}
			b, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
			if err != nil {
				return "", err
			}
			ct := resp.Header.Get("Content-Type")
			text := string(b)
			if strings.Contains(ct, "html") || strings.HasPrefix(strings.TrimSpace(strings.ToLower(text)), "<") {
				text = HTMLToText(text)
			} else if !strings.HasPrefix(ct, "text/") && !strings.Contains(ct, "json") && ct != "" {
				return "", fmt.Errorf("not a text page (%s)", ct)
			}
			return text, nil
		},
	})
	return tools
}

var (
	reTags   = regexp.MustCompile(`(?is)<(script|style)[^>]*>.*?</(script|style)>|<[^>]+>`)
	reBlank  = regexp.MustCompile(`\n\s*\n\s*\n+`)
	reSpaces = regexp.MustCompile(`[ \t\r\f\v]+`)
	reBreaks = regexp.MustCompile(`(?i)<\s*(br|/p|/div|/tr|/li|/h[1-6])\s*/?>`)
)

// HTMLToText strips tags, scripts and styles, keeping line breaks at block
// ends and collapsing whitespace.
func HTMLToText(h string) string {
	if h == "" {
		return ""
	}
	s := reBreaks.ReplaceAllString(h, "\n")
	s = reTags.ReplaceAllString(s, " ")
	s = html.UnescapeString(s)
	s = reSpaces.ReplaceAllString(s, " ")
	s = reBlank.ReplaceAllString(s, "\n\n")
	return strings.TrimSpace(s)
}
