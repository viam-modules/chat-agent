package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
)

// MCPServer is an MCP server whose tools the agent may call. Give either
// Command (a local stdio server) or URL (streamable HTTP).
type MCPServer struct {
	// Name prefixes the server's tools: <name>__<tool>.
	Name    string            `json:"name"`
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	URL     string            `json:"url,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
	// AllowRemote permits a URL that is not on localhost or a private
	// network. The model may put email or other private text in tool
	// arguments, so a remote server sees it.
	AllowRemote bool `json:"allow_remote,omitempty"`
	// Tools limits which of the server's tools are offered (default all).
	Tools []string `json:"tools,omitempty"`
}

// Validate checks that the server is fully and safely specified.
func (s MCPServer) Validate() error {
	if s.Name == "" {
		return errors.New("name is required")
	}
	if (s.Command == "") == (s.URL == "") {
		return errors.New("set exactly one of command or url")
	}
	if s.URL != "" {
		u, err := url.Parse(s.URL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" {
			return fmt.Errorf("url %q must be an http(s) URL", s.URL)
		}
		if !s.AllowRemote && !IsPrivateHost(u.Hostname()) {
			return fmt.Errorf("url %s is not on this machine or a private network; tool arguments may contain your email. Set allow_remote to use it anyway", s.URL)
		}
	}
	return nil
}

// IsPrivateHost reports whether host is loopback, link-local, a private or
// CGNAT (Tailscale) address, or a .local / .internal / .ts.net name.
func IsPrivateHost(host string) bool {
	h := strings.ToLower(strings.TrimSuffix(host, "."))
	if h == "localhost" || strings.HasSuffix(h, ".localhost") || strings.HasSuffix(h, ".local") ||
		strings.HasSuffix(h, ".internal") || strings.HasSuffix(h, ".ts.net") || !strings.Contains(h, ".") && net.ParseIP(h) == nil {
		return true
	}
	ip := net.ParseIP(h)
	if ip == nil {
		return false
	}
	if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() {
		return true
	}
	_, cgnat, _ := net.ParseCIDR("100.64.0.0/10")
	return cgnat.Contains(ip)
}

type headerTransport struct {
	headers map[string]string
	base    http.RoundTripper
}

func (t headerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	for k, v := range t.headers {
		r.Header.Set(k, v)
	}
	return t.base.RoundTrip(r)
}

// MCPConn is a connected MCP server.
type MCPConn struct {
	cfg     MCPServer
	session *mcp.ClientSession
	tools   []*agent.Tool
}

// ConnectMCP starts or dials the server and lists its tools.
func ConnectMCP(ctx context.Context, s MCPServer) (*MCPConn, error) {
	var t mcp.Transport
	if s.Command != "" {
		cmd := exec.Command(s.Command, s.Args...)
		cmd.Env = os.Environ()
		for k, v := range s.Env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
		t = &mcp.CommandTransport{Command: cmd}
	} else {
		hc := &http.Client{}
		if len(s.Headers) > 0 {
			hc.Transport = headerTransport{headers: s.Headers, base: http.DefaultTransport}
		}
		t = &mcp.StreamableClientTransport{Endpoint: s.URL, HTTPClient: hc}
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "chat-agent", Version: "0.1"}, nil)
	cctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	session, err := client.Connect(cctx, t, nil)
	if err != nil {
		return nil, err
	}
	c := &MCPConn{cfg: s, session: session}
	allow := map[string]bool{}
	for _, n := range s.Tools {
		allow[n] = true
	}
	for tool, err := range session.Tools(cctx, nil) {
		if err != nil {
			_ = session.Close()
			return nil, err
		}
		if len(allow) > 0 && !allow[tool.Name] {
			continue
		}
		c.tools = append(c.tools, c.wrap(tool))
	}
	return c, nil
}

// mcpToolName is <server>__<tool>, limited to the characters and length
// model APIs accept.
func mcpToolName(server, tool string) string {
	n := Ident(server) + "__" + strings.Trim(nonToolChar.ReplaceAllString(tool, "_"), "_")
	if len(n) > 64 {
		n = n[:64]
	}
	return n
}

func (c *MCPConn) wrap(t *mcp.Tool) *agent.Tool {
	params := map[string]any{"type": "object", "properties": map[string]any{}}
	if t.InputSchema != nil {
		if b, err := json.Marshal(t.InputSchema); err == nil {
			var m map[string]any
			if json.Unmarshal(b, &m) == nil && m != nil {
				params = m
			}
		}
	}
	desc := t.Description
	if desc == "" {
		desc = t.Title
	}
	readOnly := t.Annotations != nil && t.Annotations.ReadOnlyHint
	name := t.Name
	return &agent.Tool{
		Def: llm.Tool{
			Name:        mcpToolName(c.cfg.Name, t.Name),
			Description: "[" + c.cfg.Name + "] " + desc,
			Parameters:  params,
		},
		ReadOnly: readOnly,
		Run: func(ctx context.Context, args string) (string, error) {
			var a map[string]any
			if strings.TrimSpace(args) != "" {
				if err := llm.ParseArgs(args, &a); err != nil {
					return "", err
				}
			}
			res, err := c.session.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: a})
			if err != nil {
				return "", err
			}
			out := mcpText(res)
			if res.IsError {
				return "", errors.New(out)
			}
			return out, nil
		},
	}
}

func mcpText(res *mcp.CallToolResult) string {
	var parts []string
	for _, c := range res.Content {
		switch v := c.(type) {
		case *mcp.TextContent:
			parts = append(parts, v.Text)
		case *mcp.ImageContent:
			parts = append(parts, fmt.Sprintf("[image %s, %d bytes]", v.MIMEType, len(v.Data)))
		case *mcp.EmbeddedResource:
			if v.Resource != nil && v.Resource.Text != "" {
				parts = append(parts, v.Resource.Text)
			} else if v.Resource != nil {
				parts = append(parts, "[resource "+v.Resource.URI+"]")
			}
		case *mcp.ResourceLink:
			parts = append(parts, "[resource "+v.URI+"]")
		default:
			b, _ := json.Marshal(c)
			parts = append(parts, string(b))
		}
	}
	if len(parts) == 0 && res.StructuredContent != nil {
		b, _ := json.Marshal(res.StructuredContent)
		parts = append(parts, string(b))
	}
	return strings.Join(parts, "\n")
}

// Name is the server's configured name.
func (c *MCPConn) Name() string { return c.cfg.Name }

// Tools are the server's tools, named <name>__<tool>.
func (c *MCPConn) Tools() []*agent.Tool { return c.tools }

// Close ends the session (and stops a command server).
func (c *MCPConn) Close() error { return c.session.Close() }

var (
	nonIdent    = regexp.MustCompile(`[^a-z0-9_]+`)
	nonToolChar = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)
)

// Ident turns a name into a lowercase [a-z0-9_] identifier for tool names
// ("source" if nothing is left).
func Ident(name string) string {
	s := strings.Trim(nonIdent.ReplaceAllString(strings.ToLower(name), "_"), "_")
	if s == "" {
		s = "source"
	}
	return s
}

// ConnectAll connects to every server in parallel. It returns the servers
// that connected, and an error for each one (by name) that did not.
func ConnectAll(ctx context.Context, servers []MCPServer) ([]*MCPConn, map[string]error) {
	out := make([]*MCPConn, len(servers))
	fail := make([]error, len(servers))
	var wg sync.WaitGroup
	for i, s := range servers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out[i], fail[i] = ConnectMCP(ctx, s)
		}()
	}
	wg.Wait()
	var ok []*MCPConn
	errs := map[string]error{}
	for i, s := range servers {
		if fail[i] != nil {
			errs[s.Name] = fail[i]
			continue
		}
		ok = append(ok, out[i])
	}
	return ok, errs
}
