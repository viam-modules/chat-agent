// Package searxng is viam:chat-agent:searxng, a Viam generic component that
// installs SearXNG (a self-hosted metasearch engine) into its own
// virtualenv with uv and keeps it running on 127.0.0.1, so viam:chat-agent:agent's
// web_search has a search backend with no third-party account. Searches
// still go out to the public engines SearXNG queries.
package searxng

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
)

// Model is viam:chat-agent:searxng.
var Model = resource.NewModel("viam", "chat-agent", "searxng")

// DefaultPort is SearXNG's port unless configured.
const DefaultPort = 8890

func init() {
	resource.RegisterComponent(generic.API, Model, resource.Registration[resource.Resource, *Config]{
		Constructor: newComponent,
	})
}

// Config is the component's attributes.
type Config struct {
	// Port on 127.0.0.1 (default 8890).
	Port int `json:"port,omitempty"`
	// Host to bind (default 127.0.0.1).
	Host string `json:"host,omitempty"`
	// Ref is the SearXNG git ref to install (default: the default branch;
	// SearXNG publishes no releases). Changing it reinstalls.
	Ref string `json:"ref,omitempty"`
	// Settings are merged over the generated settings.yml (see SearXNG's
	// docs), e.g. {"engines": [...]} or {"search": {"safe_search": 1}}.
	Settings map[string]any `json:"settings,omitempty"`
}

// Validate implements resource.ConfigValidator.
func (c *Config) Validate(path string) ([]string, []string, error) {
	if c.Port < 0 || c.Port > 65535 {
		return nil, nil, fmt.Errorf("%s: port %d out of range", path, c.Port)
	}
	return nil, nil, nil
}

func (c *Config) withDefaults() Config {
	out := *c
	if out.Port == 0 {
		out.Port = DefaultPort
	}
	if out.Host == "" {
		out.Host = "127.0.0.1"
	}
	return out
}

// URL is where SearXNG answers.
func (c *Config) URL() string {
	host := c.Host
	if host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	return "http://" + net.JoinHostPort(host, strconv.Itoa(c.Port))
}

type component struct {
	resource.Named
	resource.AlwaysRebuild
	logger logging.Logger
	cfg    Config

	mu        sync.Mutex
	phase     string
	lastErr   string
	lastLines []string
	restarts  int
	cmd       *exec.Cmd

	stop context.CancelFunc
	done chan struct{}
}

func newComponent(_ context.Context, _ resource.Dependencies, conf resource.Config, logger logging.Logger) (resource.Resource, error) {
	cfg, err := resource.NativeConfig[*Config](conf)
	if err != nil {
		return nil, err
	}
	c := &component{Named: conf.ResourceName().AsNamed(), logger: logger, cfg: cfg.withDefaults(), phase: "starting", done: make(chan struct{})}
	ctx, stop := context.WithCancel(context.Background())
	c.stop = stop
	go c.run(ctx)
	return c, nil
}

func (c *component) setPhase(p, errMsg string) {
	c.mu.Lock()
	c.phase, c.lastErr = p, errMsg
	c.mu.Unlock()
}

// run installs SearXNG if needed, then keeps it running.
func (c *component) run(ctx context.Context) {
	defer close(c.done)
	backoff := 5 * time.Second
	for ctx.Err() == nil {
		bin, err := c.ensureInstalled(ctx)
		if err == nil {
			var settings string
			settings, err = c.writeSettings()
			if err == nil {
				c.setPhase("running", "")
				err = c.serve(ctx, bin, settings)
			}
		}
		if ctx.Err() != nil {
			return
		}
		c.mu.Lock()
		c.restarts++
		c.mu.Unlock()
		c.setPhase("waiting to retry", fmt.Sprint(err))
		c.logger.Warnf("searxng: %v; retrying in %s", err, backoff)
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 5*time.Minute)
	}
}

func (c *component) ensureInstalled(ctx context.Context) (string, error) {
	if bin := installedBin(); markerCurrent(c.cfg.Ref) && isExecutable(bin) {
		return bin, nil
	}
	c.setPhase("installing", "")
	c.logger.Infof("installing SearXNG into %s", venvDir())
	return install(ctx, c.cfg.Ref, c.logger.Infof)
}

// secretKey is generated once and kept in the module's data directory.
func secretKey() (string, error) {
	p := filepath.Join(dataDir(), "searxng-secret")
	if b, err := os.ReadFile(p); err == nil && len(strings.TrimSpace(string(b))) >= 32 {
		return strings.TrimSpace(string(b)), nil
	}
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	k := hex.EncodeToString(buf)
	if err := os.MkdirAll(dataDir(), 0o700); err != nil {
		return "", err
	}
	return k, os.WriteFile(p, []byte(k+"\n"), 0o600)
}

// Settings returns the settings.yml contents (JSON, which YAML accepts).
func (c *Config) settings(secret string) map[string]any {
	base := map[string]any{
		"use_default_settings": true,
		"general":              map[string]any{"instance_name": "chat-agent", "contact_url": "https://github.com/viam-modules/chat-agent"},
		"server": map[string]any{
			"secret_key": secret, "bind_address": c.Host, "port": c.Port,
			"limiter": false, "public_instance": false, "image_proxy": false,
		},
		"search": map[string]any{"formats": []any{"html", "json"}},
		"valkey": map[string]any{"url": false},
	}
	return merge(base, c.Settings)
}

// merge deep-merges over into base (maps merge, everything else replaces).
func merge(base, over map[string]any) map[string]any {
	for k, v := range over {
		if bm, ok := base[k].(map[string]any); ok {
			if om, ok := v.(map[string]any); ok {
				base[k] = merge(bm, om)
				continue
			}
		}
		base[k] = v
	}
	return base
}

func (c *component) writeSettings() (string, error) {
	secret, err := secretKey()
	if err != nil {
		return "", err
	}
	b, err := json.MarshalIndent(c.cfg.settings(secret), "", "  ")
	if err != nil {
		return "", err
	}
	p := filepath.Join(dataDir(), "searxng-settings.yml")
	return p, os.WriteFile(p, b, 0o600)
}

func (c *component) serve(ctx context.Context, bin, settings string) error {
	cmd := exec.CommandContext(ctx, bin)
	cmd.Env = append(os.Environ(), "SEARXNG_SETTINGS_PATH="+settings)
	cmd.Cancel = func() error { return cmd.Process.Signal(os.Interrupt) }
	cmd.WaitDelay = 10 * time.Second
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	c.mu.Lock()
	c.cmd = cmd
	c.mu.Unlock()
	c.logger.Infof("SearXNG running at %s (pid %d)", c.cfg.URL(), cmd.Process.Pid)
	c.pump(out)
	err = cmd.Wait()
	c.mu.Lock()
	c.cmd = nil
	c.mu.Unlock()
	if err == nil {
		err = errors.New("exited")
	}
	return fmt.Errorf("searxng exited: %w", err)
}

// pump keeps SearXNG's recent output for status. It logs at debug only:
// SearXNG logs routine engine failures as errors.
func (c *component) pump(r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		c.logger.Debug(line)
		c.mu.Lock()
		c.lastLines = append(c.lastLines, line)
		if len(c.lastLines) > 200 {
			c.lastLines = c.lastLines[len(c.lastLines)-100:]
		}
		c.mu.Unlock()
	}
}

// DoCommand: {"command": "status"} (default), or {"command": "search",
// "query": "...", "limit": 10}, which also makes this component usable as
// a chat search component.
func (c *component) DoCommand(ctx context.Context, cmd map[string]any) (map[string]any, error) {
	switch verb, _ := cmd["command"].(string); verb {
	case "", "status":
		return c.status(ctx), nil
	case "search":
		q, _ := cmd["query"].(string)
		limit := 10
		if l, ok := cmd["limit"].(float64); ok && l > 0 {
			limit = int(l)
		}
		return c.search(ctx, q, limit)
	case "get":
		return nil, errors.New("searxng has no get; fetch the result's url instead")
	default:
		return nil, fmt.Errorf("unknown command %q (known: status, search)", verb)
	}
}

func (c *component) status(ctx context.Context) map[string]any {
	c.mu.Lock()
	out := map[string]any{"url": c.cfg.URL(), "phase": c.phase, "restarts": c.restarts}
	if c.lastErr != "" {
		out["error"] = c.lastErr
	}
	lines := append([]string(nil), c.lastLines[max(0, len(c.lastLines)-20):]...)
	c.mu.Unlock()
	rctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(rctx, http.MethodGet, c.cfg.URL()+"/healthz", nil)
	resp, err := http.DefaultClient.Do(req)
	out["ready"] = err == nil && resp.StatusCode == http.StatusOK
	if err == nil {
		resp.Body.Close()
	}
	if out["ready"] != true {
		out["recent_output"] = lines
	}
	return out
}

func (c *component) search(ctx context.Context, q string, limit int) (map[string]any, error) {
	if strings.TrimSpace(q) == "" {
		return nil, errors.New("query is required")
	}
	u := c.cfg.URL() + "/search?" + url.Values{"q": {q}, "format": {"json"}}.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("searxng not answering (still installing?): %w", err)
	}
	defer resp.Body.Close()
	var body struct {
		Results []struct {
			Title         string `json:"title"`
			URL           string `json:"url"`
			Content       string `json:"content"`
			PublishedDate string `json:"publishedDate"`
		} `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return nil, err
	}
	var results []any
	for _, r := range body.Results[:min(limit, len(body.Results))] {
		m := map[string]any{"id": r.URL, "url": r.URL, "title": r.Title, "snippet": r.Content}
		if r.PublishedDate != "" {
			m["date"] = r.PublishedDate
		}
		results = append(results, m)
	}
	return map[string]any{"results": results}, nil
}

func (c *component) Close(context.Context) error {
	c.stop()
	<-c.done
	return nil
}
