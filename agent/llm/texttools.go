package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

// TextTools adapts a model without native tool calling. Tools are described
// in the system prompt in the Hermes format (<tool_call>{json}</tool_call>),
// which Qwen, Hermes, Llama-3 fine-tunes and most open coding models were
// trained on, and calls are parsed back out of the reply text.
type TextTools struct {
	Inner Client
}

const toolOpen, toolClose = "<tool_call>", "</tool_call>"

var toolCallRE = regexp.MustCompile(`(?s)<tool_call>\s*(.*?)\s*(?:</tool_call>|$)`)

// Chat implements Client.
func (t *TextTools) Chat(ctx context.Context, req *Request, onDelta func(Delta)) (*Response, error) {
	r := *req
	r.Tools = nil
	r.System = req.System + toolPrompt(req.Tools)
	r.Messages = encodeToolMessages(req.Messages)

	var f deltaFilter
	resp, err := t.Inner.Chat(ctx, &r, func(d Delta) {
		d.Text = f.push(d.Text)
		if onDelta != nil && (d.Text != "" || d.Reasoning != "") {
			onDelta(d)
		}
	})
	if err != nil {
		return nil, err
	}
	content, calls := ParseTextToolCalls(resp.Message.Content)
	resp.Message.Content = content
	resp.Message.ToolCalls = append(resp.Message.ToolCalls, calls...)
	return resp, nil
}

func toolPrompt(tools []Tool) string {
	if len(tools) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\n# Tools\n\nYou may call one or more functions to assist with the user query. The available functions are listed in <tools></tools>:\n<tools>\n")
	for _, t := range tools {
		js, _ := json.Marshal(map[string]any{"type": "function", "function": t})
		b.Write(js)
		b.WriteByte('\n')
	}
	b.WriteString("</tools>\n\nTo call a function, reply with a JSON object holding its name and arguments inside <tool_call></tool_call> tags, one tag per call:\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"main.go\"}}\n</tool_call>\nResults come back inside <tool_response></tool_response> tags. When you are done, reply without any tool_call.")
	return b.String()
}

// encodeToolMessages rewrites native tool-call history into plain text.
func encodeToolMessages(in []Message) []Message {
	out := make([]Message, 0, len(in))
	for _, m := range in {
		switch {
		case m.Role == RoleAssistant && len(m.ToolCalls) > 0:
			var b strings.Builder
			b.WriteString(m.Content)
			for _, tc := range m.ToolCalls {
				args := strings.TrimSpace(tc.Args)
				if args == "" || !json.Valid([]byte(args)) {
					args = "{}"
				}
				fmt.Fprintf(&b, "\n%s\n{\"name\": %q, \"arguments\": %s}\n%s", toolOpen, tc.Name, args, toolClose)
			}
			out = append(out, Message{Role: RoleAssistant, Content: strings.TrimSpace(b.String())})
		case m.Role == RoleTool:
			block := fmt.Sprintf("<tool_response name=%q>\n%s\n</tool_response>", m.Name, m.Content)
			if n := len(out); n > 0 && out[n-1].Role == RoleUser && strings.HasPrefix(out[n-1].Content, "<tool_response") {
				out[n-1].Content += "\n" + block
			} else {
				out = append(out, Message{Role: RoleUser, Content: block})
			}
		default:
			out = append(out, Message{Role: m.Role, Content: m.Content})
		}
	}
	return out
}

// ParseTextToolCalls extracts <tool_call> blocks from text, returning the
// remaining prose and the calls.
func ParseTextToolCalls(text string) (string, []ToolCall) {
	locs := toolCallRE.FindAllStringSubmatchIndex(text, -1)
	if len(locs) == 0 {
		return text, nil
	}
	var calls []ToolCall
	var prose strings.Builder
	last := 0
	for _, l := range locs {
		prose.WriteString(text[last:l[0]])
		last = l[1]
		body := strings.TrimSpace(text[l[2]:l[3]])
		var c struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
			Params    json.RawMessage `json:"parameters"`
		}
		if ParseArgs(body, &c) != nil || c.Name == "" {
			continue
		}
		args := c.Arguments
		if len(args) == 0 {
			args = c.Params
		}
		// Arguments sometimes arrive as a JSON string holding JSON.
		var s string
		if json.Unmarshal(args, &s) == nil {
			args = json.RawMessage(s)
		}
		if len(args) == 0 {
			args = json.RawMessage("{}")
		}
		calls = append(calls, ToolCall{ID: fmt.Sprintf("call_%d", len(calls)), Name: c.Name, Args: string(args)})
	}
	prose.WriteString(text[last:])
	return strings.TrimSpace(prose.String()), calls
}

// deltaFilter hides <tool_call> blocks from the streamed text, holding back
// a possible partial opening tag at the end of each chunk.
type deltaFilter struct {
	pending string
	inCall  bool
}

func (f *deltaFilter) push(s string) string {
	if f.inCall {
		return ""
	}
	s = f.pending + s
	f.pending = ""
	if i := strings.Index(s, toolOpen); i >= 0 {
		f.inCall = true
		return s[:i]
	}
	for k := len(toolOpen) - 1; k > 0; k-- {
		if strings.HasSuffix(s, toolOpen[:k]) {
			f.pending = s[len(s)-k:]
			return s[:len(s)-k]
		}
	}
	return s
}
