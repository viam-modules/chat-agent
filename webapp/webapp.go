// Package webapp is viam:chat-agent:webapp, a Viam generic component that serves a
// browser UI for one or more viam:chat-agent:agent components.
//
// The page is TypeScript on the Viam TypeScript SDK (see src/). It connects
// to the machine over WebRTC through app.viam.com and calls the chat
// components' DoCommand session verbs itself, the same way
// viam-chartplotter's UI does. This component only serves the built page,
// a config.json naming the chat components, and cookies carrying the
// machine's address and API key (from the module's environment) so the page
// can connect. The same page also runs as a Viam application (meta.json).
//
// Nothing is stored here: conversations, their history, and their context
// (including the compaction summary that keeps a long conversation inside
// the model's context window) are stored by each chat component in MongoDB.
package webapp

import (
	"context"
	"crypto/subtle"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"strconv"
	"time"

	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
	rutils "go.viam.com/rdk/utils"
)

// Model is viam:chat-agent:webapp.
var Model = resource.NewModel("viam", "chat-agent", "webapp")

// DefaultPort is used when the config sets none.
const DefaultPort = 8888

func init() {
	resource.RegisterComponent(generic.API, Model, resource.Registration[resource.Resource, *Config]{
		Constructor: newComponent,
	})
}

// Config is the component's attributes.
type Config struct {
	// Port to listen on (default 8888).
	Port int `json:"port,omitempty"`
	// Host to bind (default all interfaces). Use 127.0.0.1 to keep the UI
	// local to the machine.
	Host string `json:"host,omitempty"`
	// Chats are the names of the viam:chat-agent:agent components to offer; the
	// first is the default. Empty: the page finds them by asking every
	// generic component on the machine for its models.
	Chats []string `json:"chats,omitempty"`
	// Password, if set, requires HTTP basic auth (any user name) before the
	// page, and with it the machine's API key, is served.
	Password string `json:"password,omitempty"`
	// Title shown in the page header (default "Chat").
	Title string `json:"title,omitempty"`
}

// Validate implements resource.ConfigValidator.
func (c *Config) Validate(path string) ([]string, []string, error) {
	seen := map[string]bool{}
	for _, n := range c.Chats {
		if n == "" {
			return nil, nil, fmt.Errorf("%s: chats contains an empty name", path)
		}
		if seen[n] {
			return nil, nil, fmt.Errorf("%s: chats lists %q twice", path, n)
		}
		seen[n] = true
	}
	if c.Port < 0 || c.Port > 65535 {
		return nil, nil, fmt.Errorf("%s: port %d out of range", path, c.Port)
	}
	return nil, nil, nil
}

// Addr is the listen address the config asks for.
func (c *Config) Addr() string {
	port := c.Port
	if port == 0 {
		port = DefaultPort
	}
	return net.JoinHostPort(c.Host, strconv.Itoa(port))
}

//go:embed all:dist
var embedded embed.FS

// Dist is the built page (webapp/dist, from `make webapp`).
func Dist() fs.FS {
	sub, err := fs.Sub(embedded, "dist")
	if err != nil {
		panic(err)
	}
	return sub
}

type component struct {
	resource.Named
	resource.AlwaysRebuild
	logger logging.Logger

	srv  *http.Server
	ln   net.Listener
	done chan struct{}
}

func newComponent(_ context.Context, _ resource.Dependencies, conf resource.Config, logger logging.Logger) (resource.Resource, error) {
	cfg, err := resource.NativeConfig[*Config](conf)
	if err != nil {
		return nil, err
	}
	return Start(conf.ResourceName(), cfg, Dist(), logger)
}

// Start listens and serves the page from dist (exported for tests and tools).
func Start(name resource.Name, cfg *Config, dist fs.FS, logger logging.Logger) (resource.Resource, error) {
	if _, err := fs.Stat(dist, "index.html"); err != nil {
		logger.Warnf("the web app was built without its page (run `make webapp`); serving a placeholder")
	}
	creds := MachineCookies()
	if len(creds) == 0 {
		logger.Warnf("no %s/%s/%s in the environment: the page will need ?host=&api-key=&authEntity= to connect",
			rutils.MachineFQDNEnvVar, rutils.APIKeyIDEnvVar, rutils.APIKeyEnvVar)
	}
	ln, err := net.Listen("tcp", cfg.Addr())
	if err != nil {
		return nil, err
	}
	c := &component{
		Named:  name.AsNamed(),
		logger: logger,
		ln:     ln,
		done:   make(chan struct{}),
		srv:    &http.Server{Handler: NewHandler(cfg, dist, creds), ReadHeaderTimeout: 10 * time.Second},
	}
	go func() {
		defer close(c.done)
		if err := c.srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Errorf("web app server: %v", err)
		}
	}()
	logger.Infof("chat-agent web app listening on http://%s", ln.Addr())
	return c, nil
}

func (c *component) DoCommand(context.Context, map[string]any) (map[string]any, error) {
	return map[string]any{"addr": c.ln.Addr().String()}, nil
}

func (c *component) Close(ctx context.Context) error {
	sctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	err := c.srv.Shutdown(sctx)
	if err != nil {
		err = c.srv.Close()
	}
	<-c.done
	return err
}

// MachineCookies are the cookies the page reads to connect to this machine:
// host, api-key-id, and api-key, from the environment viam-server gives
// modules. Nil when any is missing.
func MachineCookies() []*http.Cookie {
	var out []*http.Cookie
	for _, kv := range [][2]string{
		{"host", rutils.MachineFQDNEnvVar},
		{"api-key-id", rutils.APIKeyIDEnvVar},
		{"api-key", rutils.APIKeyEnvVar},
	} {
		v := os.Getenv(kv[1])
		if v == "" {
			return nil
		}
		out = append(out, &http.Cookie{Name: kv[0], Value: v, Path: "/", SameSite: http.SameSiteStrictMode})
	}
	return out
}

const placeholder = `<!DOCTYPE html><title>Chat</title><p>This build of viam:chat-agent has no web page. Run <code>make webapp</code> (needs Node.js) and rebuild the module.</p>`

// NewHandler serves dist, config.json, and the machine cookies.
func NewHandler(cfg *Config, dist fs.FS, cookies []*http.Cookie) http.Handler {
	title := cfg.Title
	if title == "" {
		title = "Chat"
	}
	chats := cfg.Chats
	if chats == nil {
		chats = []string{}
	}
	conf, _ := json.Marshal(map[string]any{"title": title, "chats": chats})
	_, err := fs.Stat(dist, "index.html")
	built := err == nil

	mux := http.NewServeMux()
	mux.HandleFunc("GET /config.json", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write(conf)
	})
	if built {
		mux.Handle("GET /", http.FileServerFS(dist))
	} else {
		mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte(placeholder))
		})
	}

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if cfg.Password != "" {
			_, pw, ok := r.BasicAuth()
			if !ok || subtle.ConstantTimeCompare([]byte(pw), []byte(cfg.Password)) != 1 {
				w.Header().Set("WWW-Authenticate", `Basic realm="chat-agent"`)
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
		}
		for _, c := range cookies {
			http.SetCookie(w, c)
		}
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("X-Frame-Options", "DENY")
		mux.ServeHTTP(w, r)
	})
}
