package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
	agenttools "github.com/viam-modules/chat-agent/agent/tools"
)

// SearchSource is a Viam component the agent can search. Any component
// works if its DoCommand answers two verbs:
//
//	{"command": "search", "query": "...", "limit": 10}
//	  -> {"results": [{"id": "...", "title": "...", "snippet": "...", "date": "...", "url": "..."}, ...]}
//	{"command": "get", "id": "..."}
//	  -> {"text": "..."}  (plus any other fields; title/date/url are shown)
//
// Results may carry other fields; they are shown to the model as given.
type SearchSource struct {
	// Name is the component's name.
	Name string `json:"name"`
	// Description tells the model what the source holds, e.g. "Notion
	// pages from work" (default: "the <name> search source").
	Description string `json:"description,omitempty"`
}

// Doer is the part of a resource a search source needs.
type Doer interface {
	DoCommand(ctx context.Context, cmd map[string]any) (map[string]any, error)
}

var ()

// toolSuffix turns a component name into a tool-name-safe suffix.
func toolSuffix(name string) string { return agenttools.Ident(name) }

// SearchTools returns search_<name> and get_<name> for one source.
func SearchTools(src SearchSource, d Doer) []*agent.Tool {
	suffix := toolSuffix(src.Name)
	what := src.Description
	if what == "" {
		what = "the " + src.Name + " search source"
	}
	return []*agent.Tool{
		{
			Def: llm.Tool{
				Name:        "search_" + suffix,
				Description: "Search " + what + ". Returns one line per result with its id; read a result in full with get_" + suffix + ".",
				Parameters: agent.Object(map[string]any{
					"query": agent.String("what to search for"),
					"limit": agent.Integer("max results (default 10, max 50)"),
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
					return "", fmt.Errorf("query is required")
				}
				if a.Limit <= 0 {
					a.Limit = 10
				}
				a.Limit = min(a.Limit, 50)
				res, err := d.DoCommand(ctx, map[string]any{"command": "search", "query": a.Query, "limit": a.Limit})
				if err != nil {
					return "", err
				}
				return formatResults(res), nil
			},
		},
		{
			Def: llm.Tool{
				Name:        "get_" + suffix,
				Description: "Read one result from " + what + " in full, by the id search_" + suffix + " returned.",
				Parameters:  agent.Object(map[string]any{"id": agent.String("result id")}, "id"),
			},
			ReadOnly: true,
			Run: func(ctx context.Context, args string) (string, error) {
				var a struct {
					ID string `json:"id"`
				}
				if err := llm.ParseArgs(args, &a); err != nil {
					return "", err
				}
				if a.ID == "" {
					return "", fmt.Errorf("id is required")
				}
				res, err := d.DoCommand(ctx, map[string]any{"command": "get", "id": a.ID})
				if err != nil {
					return "", err
				}
				return formatDoc(res), nil
			},
		},
	}
}

func str(m map[string]any, k string) string {
	switch v := m[k].(type) {
	case string:
		return v
	case nil:
		return ""
	default:
		return fmt.Sprint(v)
	}
}

func formatResults(res map[string]any) string {
	list, ok := res["results"].([]any)
	if !ok {
		return dump(res)
	}
	if len(list) == 0 {
		return "No results."
	}
	var b strings.Builder
	for _, it := range list {
		m, ok := it.(map[string]any)
		if !ok {
			fmt.Fprintf(&b, "- %v\n", it)
			continue
		}
		fmt.Fprintf(&b, "- id=%s", str(m, "id"))
		for _, k := range []string{"date", "title"} {
			if v := str(m, k); v != "" {
				fmt.Fprintf(&b, " | %s", v)
			}
		}
		if v := str(m, "snippet"); v != "" {
			fmt.Fprintf(&b, " | %s", strings.Join(strings.Fields(v), " "))
		}
		if v := str(m, "url"); v != "" {
			fmt.Fprintf(&b, " | %s", v)
		}
		var extra []string
		for k, v := range m {
			switch k {
			case "id", "date", "title", "snippet", "url":
			default:
				extra = append(extra, fmt.Sprintf("%s=%v", k, v))
			}
		}
		if len(extra) > 0 {
			sort.Strings(extra)
			fmt.Fprintf(&b, " | %s", strings.Join(extra, " "))
		}
		b.WriteString("\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func formatDoc(res map[string]any) string {
	text, ok := res["text"].(string)
	if !ok {
		return dump(res)
	}
	var b strings.Builder
	for _, k := range []string{"title", "date", "url"} {
		if v := str(res, k); v != "" {
			fmt.Fprintf(&b, "%s: %s\n", k, v)
		}
	}
	if b.Len() > 0 {
		b.WriteString("\n")
	}
	b.WriteString(text)
	return b.String()
}

func dump(v any) string {
	out, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Sprint(v)
	}
	return string(out)
}
