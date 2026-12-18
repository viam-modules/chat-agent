package agent

import (
	"context"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// Tool is one tool the model can call.
type Tool struct {
	Def llm.Tool
	// ReadOnly tools may run concurrently with other read-only calls from
	// the same reply.
	ReadOnly bool
	// Run executes a call. args is the JSON argument object as the model
	// sent it; decode it with llm.ParseArgs, which tolerates the small
	// mistakes local models make. A returned error is shown to the model.
	Run func(ctx context.Context, args string) (string, error)
}

// Workspace is per-session state beyond the conversation, e.g. a coding
// agent's in-memory files. Besides Tools, a workspace may implement
// ExtUpdater, Checkpointer, and io.Closer-like Close(ctx).
type Workspace interface {
	// Tools are offered to the model after Config.Tools.
	Tools() []*Tool
}

// ExtUpdater writes live header fields (file counts, a repo's branch) into
// the session header's Ext map. It is called with the session locked,
// whenever the header is read or stored.
type ExtUpdater interface {
	UpdateExt(ext map[string]any)
}

// Checkpointer persists workspace changes. Checkpoint is called with the
// session locked each time the session checkpoints, and returns writes to
// run, in order, on the session's background writer.
type Checkpointer interface {
	Checkpoint() []func(context.Context) error
}

// WorkspaceCloser releases a workspace's resources when its session leaves
// memory.
type WorkspaceCloser interface {
	Close(ctx context.Context) error
}

// LoadWorkspaceFunc rebuilds the workspace of a stored session.
type LoadWorkspaceFunc func(ctx context.Context, s *Session) (Workspace, error)

// JSON Schema helpers for tool parameters.

// Object is an object schema with the given properties.
func Object(props map[string]any, required ...string) map[string]any {
	if required == nil {
		required = []string{}
	}
	return map[string]any{"type": "object", "properties": props, "required": required}
}

// String is a string property.
func String(desc string) map[string]any { return map[string]any{"type": "string", "description": desc} }

// Integer is an integer property.
func Integer(desc string) map[string]any {
	return map[string]any{"type": "integer", "description": desc}
}

// Boolean is a boolean property.
func Boolean(desc string) map[string]any {
	return map[string]any{"type": "boolean", "description": desc}
}
