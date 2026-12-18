// Package agent is a tool-using chat agent loop built for local models and
// long-lived sessions: every session's history and UI event log are
// persisted (package store, MongoDB in production), the model can be any
// chat model, local or remote (package llm), and the tools are supplied by
// whoever embeds it.
//
// A plain chat agent passes its tools in Config.Tools. An agent that keeps
// per-session state (a coding agent's in-memory files and git repo, for
// example) gives each session a Workspace, which contributes tools and
// header fields and persists its own state at every checkpoint.
package agent

import (
	"fmt"
	"sort"
	"strings"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// ModelConfig describes one model endpoint.
type ModelConfig struct {
	// Provider is "openrouter", "openai" (any OpenAI-compatible server:
	// llama.cpp, vLLM, LM Studio, SGLang, ...), or "ollama" (native API).
	Provider string `json:"provider"`
	BaseURL  string `json:"base_url,omitempty"`
	APIKey   string `json:"api_key,omitempty"`
	// Model is the provider's model id; defaults to the config key. For
	// vLLM serving LoRA adapters, this is the adapter's served name.
	Model string `json:"model,omitempty"`
	// ContextWindow in tokens; drives compaction (and num_ctx for Ollama).
	ContextWindow int `json:"context_window,omitempty"`
	// MaxTokens caps each reply.
	MaxTokens int `json:"max_tokens,omitempty"`
	// ToolMode is "native" (default) or "text" for models without tool
	// calling support.
	ToolMode    string   `json:"tool_mode,omitempty"`
	Temperature *float64 `json:"temperature,omitempty"`
	// PromptCache turns on cache_control breakpoints. Defaults on for
	// OpenRouter anthropic/* and google/* models.
	PromptCache *bool             `json:"prompt_cache,omitempty"`
	Headers     map[string]string `json:"headers,omitempty"`
	Extra       map[string]any    `json:"extra,omitempty"`
	KeepAlive   string            `json:"keep_alive,omitempty"` // ollama
	// Client, when set, is used as is and Provider, BaseURL and the other
	// connection settings are ignored. Programs set it to reach a model
	// through their own API (e.g. a Viam ChatModel service).
	Client llm.Client `json:"-"`
}

// Config configures a Manager.
type Config struct {
	// Models are named model endpoints.
	Models map[string]ModelConfig `json:"models,omitempty"`
	// DefaultModel is used when a session names none.
	DefaultModel string `json:"default_model,omitempty"`
	// OpenRouterAPIKey lets any OpenRouter model id ("vendor/model") be used
	// without listing it in Models.
	OpenRouterAPIKey string `json:"openrouter_api_key,omitempty"`
	// OpenRouterHeaders are sent with OpenRouter requests (app attribution).
	OpenRouterHeaders map[string]string `json:"-"`
	// OllamaURL and LocalURL are the defaults for "ollama:<model>" and
	// "local:<model>" names (default http://localhost:11434 and
	// http://localhost:8080/v1).
	OllamaURL string `json:"ollama_url,omitempty"`
	LocalURL  string `json:"local_url,omitempty"`
	// OnlyListedModels refuses any model name not in Models: no
	// "ollama:", "local:", or OpenRouter fallbacks. For programs that must
	// reach models only through their own clients.
	OnlyListedModels bool `json:"-"`

	// MaxSteps bounds model calls per user message (default 100).
	MaxSteps int `json:"max_steps,omitempty"`
	// MaxToolOutput caps the characters of one tool result kept in context
	// (default 30000).
	MaxToolOutput int `json:"max_tool_output,omitempty"`

	// SystemPrompt is the fixed system prompt (default DefaultSystemPrompt).
	// A session's Instructions are appended under InstructionsHeading.
	SystemPrompt        string `json:"system_prompt,omitempty"`
	InstructionsHeading string `json:"-"`
	// CompactSystem and CompactPrompt drive context compaction (defaults
	// are generic; a coding agent asks to keep file changes, for example).
	CompactSystem string `json:"-"`
	CompactPrompt string `json:"-"`

	// AutoTitle has the session's model name conversations whose title the
	// user hasn't set: after the first exchange, and again once the
	// conversation has a few turns. TitlePrompt overrides the instruction.
	AutoTitle   bool   `json:"auto_title,omitempty"`
	TitlePrompt string `json:"-"`

	// Tools are available in every session, before any workspace tools.
	Tools []*Tool `json:"-"`
	// AliasTool maps a call to an unknown tool onto a known one (models
	// often guess names like "cat" or "bash"). Optional.
	AliasTool func(name, args string) (string, string, bool) `json:"-"`
	// LoadWorkspace rebuilds a stored session's workspace when it is loaded
	// back into memory. Optional; without it, loaded sessions have none.
	LoadWorkspace LoadWorkspaceFunc `json:"-"`

	Logf func(format string, args ...any) `json:"-"`
}

// DefaultSystemPrompt is used when Config.SystemPrompt is empty.
const DefaultSystemPrompt = `You are a helpful assistant. Use your tools when they help you answer accurately: look things up rather than guessing, and say so when you can't find something. When several tool calls don't depend on each other, make them in the same reply. Be concise.`

const defaultCompactSystem = "You summarize assistant conversations precisely."

const defaultCompactPrompt = `Summarize the conversation so far so that it can continue from the summary alone. Include: the user's goals and requests (verbatim where important), decisions made, important facts learned (with the identifiers of any sources looked up), and open questions or next steps. Be complete but concise.`

func (c *Config) withDefaults() Config {
	out := *c
	if out.MaxSteps <= 0 {
		out.MaxSteps = 100
	}
	if out.MaxToolOutput <= 0 {
		out.MaxToolOutput = 30000
	}
	if out.OllamaURL == "" {
		out.OllamaURL = "http://localhost:11434"
	}
	if out.LocalURL == "" {
		out.LocalURL = "http://localhost:8080/v1"
	}
	if out.SystemPrompt == "" {
		out.SystemPrompt = DefaultSystemPrompt
	}
	if out.InstructionsHeading == "" {
		out.InstructionsHeading = "# Context"
	}
	if out.CompactSystem == "" {
		out.CompactSystem = defaultCompactSystem
	}
	if out.CompactPrompt == "" {
		out.CompactPrompt = defaultCompactPrompt
	}
	if out.TitlePrompt == "" {
		out.TitlePrompt = defaultTitlePrompt
	}
	if out.Logf == nil {
		out.Logf = func(string, ...any) {}
	}
	return out
}

func (c *Config) systemPrompt(instructions string) string {
	p := c.SystemPrompt
	if instructions != "" {
		p += "\n\n" + c.InstructionsHeading + "\n\n" + instructions
	}
	return p
}

// Model is a resolved, ready-to-call model.
type Model struct {
	Name   string
	Config ModelConfig
	Client llm.Client
}

// ResolveModel turns a model name into a client. Names are looked up in
// Models first; otherwise "ollama:<m>" and "local:<m>" select a local
// server, and anything else is treated as an OpenRouter model id.
func (c *Config) ResolveModel(name string) (*Model, error) {
	if name == "" {
		name = c.DefaultModel
	}
	if name == "" {
		return nil, fmt.Errorf("no model given and no default_model configured")
	}
	localURL, ollamaURL := c.LocalURL, c.OllamaURL
	if localURL == "" {
		localURL = "http://localhost:8080/v1"
	}
	if ollamaURL == "" {
		ollamaURL = "http://localhost:11434"
	}
	mc, ok := c.Models[name]
	if !ok && c.OnlyListedModels {
		names := make([]string, 0, len(c.Models))
		for n := range c.Models {
			names = append(names, n)
		}
		sort.Strings(names)
		return nil, fmt.Errorf("unknown model %q (available: %s)", name, strings.Join(names, ", "))
	}
	if !ok {
		switch {
		case strings.HasPrefix(name, "ollama:"):
			mc = ModelConfig{Provider: "ollama", BaseURL: ollamaURL, Model: strings.TrimPrefix(name, "ollama:")}
		case strings.HasPrefix(name, "local:"):
			mc = ModelConfig{Provider: "openai", BaseURL: localURL, Model: strings.TrimPrefix(name, "local:")}
		case c.OpenRouterAPIKey != "":
			mc = ModelConfig{Provider: "openrouter", Model: strings.TrimPrefix(name, "openrouter:")}
		default:
			return nil, fmt.Errorf("unknown model %q (not in models, and no openrouter_api_key)", name)
		}
	}
	if mc.Model == "" {
		mc.Model = name
	}
	if mc.Provider == "" && mc.Client == nil {
		mc.Provider = "openrouter"
	}
	client := mc.Client
	switch {
	case client != nil:
		if mc.ContextWindow == 0 {
			mc.ContextWindow = 32768
		}
	default:
		switch mc.Provider {
		case "openrouter":
			key := mc.APIKey
			if key == "" {
				key = c.OpenRouterAPIKey
			}
			if key == "" {
				return nil, fmt.Errorf("model %q: no OpenRouter API key", name)
			}
			oc := llm.NewOpenRouter(key)
			if mc.BaseURL != "" {
				oc.BaseURL = mc.BaseURL
			}
			for k, v := range c.OpenRouterHeaders {
				oc.Headers[k] = v
			}
			for k, v := range mc.Headers {
				oc.Headers[k] = v
			}
			for k, v := range mc.Extra {
				oc.Extra[k] = v
			}
			if mc.PromptCache != nil {
				oc.PromptCache = *mc.PromptCache
			} else {
				oc.PromptCache = strings.HasPrefix(mc.Model, "anthropic/") || strings.HasPrefix(mc.Model, "google/")
			}
			if mc.ContextWindow == 0 {
				mc.ContextWindow = 128000
			}
			client = oc
		case "openai", "local":
			base := mc.BaseURL
			if base == "" {
				base = localURL
			}
			oc := &llm.OpenAI{BaseURL: base, APIKey: mc.APIKey, Headers: mc.Headers, Extra: mc.Extra, Local: isSelfHosted(base)}
			if mc.PromptCache != nil {
				oc.PromptCache = *mc.PromptCache
			}
			if mc.ContextWindow == 0 {
				mc.ContextWindow = 32768
			}
			client = oc
		case "ollama":
			base := mc.BaseURL
			if base == "" {
				base = ollamaURL
			}
			client = &llm.Ollama{BaseURL: base, KeepAlive: mc.KeepAlive, Options: mc.Extra}
			if mc.ContextWindow == 0 {
				mc.ContextWindow = 32768
			}
		default:
			return nil, fmt.Errorf("model %q: unknown provider %q", name, mc.Provider)
		}
	}
	if mc.MaxTokens == 0 {
		mc.MaxTokens = min(8192, mc.ContextWindow/4)
	}
	switch mc.ToolMode {
	case "", "native":
	case "text":
		client = &llm.TextTools{Inner: client}
	default:
		return nil, fmt.Errorf("model %q: tool_mode must be native or text", name)
	}
	return &Model{Name: name, Config: mc, Client: client}, nil
}

// isSelfHosted guesses whether an OpenAI-compatible URL is a self-hosted
// server (llama.cpp, vLLM, ...) that understands cache_prompt, as opposed
// to a hosted API that may reject unknown fields.
func isSelfHosted(u string) bool {
	for _, h := range []string{"api.openai.com", "openrouter.ai", "api.together", "api.groq.com", "api.fireworks.ai", "api.deepseek.com", "api.mistral.ai"} {
		if strings.Contains(u, h) {
			return false
		}
	}
	return true
}
