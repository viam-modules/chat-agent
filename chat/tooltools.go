package chat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"time"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
)

// ToolSource is a Viam component that gives the agent tools of its own. Any
// resource works if its DoCommand answers two verbs:
//
//	{"command": "tools", "user_name": "...", "user_emails": ["..."]}
//	  -> {"tools": [{"name": "search_mail", "description": "...",
//	                 "parameters": {<JSON Schema object>}, "read_only": true}, ...],
//	      "prompt": "optional text for the system prompt"}
//	{"command": "call_tool", "name": "search_mail", "arguments": {...}}
//	  -> {"result": "text shown to the model"}
//
// The tool list is read once when the chat starts (reconfigure the chat to
// read it again). A call_tool error is shown to the model. This is how
// private data sources (a mail archive, a notes database) plug in without
// the chat knowing their schema.
type ToolSource struct {
	// Name is the component's name.
	Name string `json:"name"`
	// Prompt replaces the prompt text the component sends ("-" for none).
	Prompt string `json:"prompt,omitempty"`
}

var toolNameRE = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

// toolSpec is one entry of a "tools" reply.
type toolSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
	ReadOnly    bool           `json:"read_only"`
}

// ComponentTools asks one tool component for its tools and returns them,
// with the prompt text to add to the system prompt.
func ComponentTools(ctx context.Context, src ToolSource, d Doer, userName string, userEmails []string) ([]*agent.Tool, string, error) {
	if d == nil {
		return nil, "", errors.New("not found")
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	emails := make([]any, len(userEmails))
	for i, e := range userEmails {
		emails[i] = e
	}
	res, err := d.DoCommand(ctx, map[string]any{"command": "tools", "user_name": userName, "user_emails": emails})
	if err != nil {
		return nil, "", fmt.Errorf("listing tools: %w", err)
	}
	// Round-trip through JSON: DoCommand replies arrive as generic maps.
	raw, err := json.Marshal(res)
	if err != nil {
		return nil, "", err
	}
	var reply struct {
		Tools  []toolSpec `json:"tools"`
		Prompt string     `json:"prompt"`
	}
	if err := json.Unmarshal(raw, &reply); err != nil {
		return nil, "", fmt.Errorf("bad tools reply: %w", err)
	}
	var out []*agent.Tool
	for _, spec := range reply.Tools {
		if !toolNameRE.MatchString(spec.Name) {
			return nil, "", fmt.Errorf("bad tool name %q", spec.Name)
		}
		params := spec.Parameters
		if params == nil {
			params = agent.Object(map[string]any{})
		}
		name := spec.Name
		out = append(out, &agent.Tool{
			Def:      llm.Tool{Name: name, Description: spec.Description, Parameters: params},
			ReadOnly: spec.ReadOnly,
			Run: func(ctx context.Context, args string) (string, error) {
				a := map[string]any{}
				if err := llm.ParseArgs(args, &a); err != nil {
					return "", err
				}
				res, err := d.DoCommand(ctx, map[string]any{"command": "call_tool", "name": name, "arguments": a})
				if err != nil {
					return "", err
				}
				if r, ok := res["result"].(string); ok {
					return r, nil
				}
				return dump(res), nil
			},
		})
	}
	prompt := reply.Prompt
	switch src.Prompt {
	case "":
	case "-":
		prompt = ""
	default:
		prompt = src.Prompt
	}
	return out, prompt, nil
}

// dedupeTools drops tools whose name an earlier tool already has, calling
// dup for each one dropped.
func dedupeTools(tools []*agent.Tool, dup func(name string)) []*agent.Tool {
	seen := map[string]bool{}
	out := tools[:0]
	for _, t := range tools {
		if seen[t.Def.Name] {
			dup(t.Def.Name)
			continue
		}
		seen[t.Def.Name] = true
		out = append(out, t)
	}
	return out
}
