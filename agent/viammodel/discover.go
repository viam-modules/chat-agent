package viammodel

import (
	"context"
	"errors"
	"fmt"
	"time"

	"go.viam.com/rdk/services/chatmodel"

	"github.com/viam-modules/chat-agent/agent"
)

// Discover lists the models of each service in order. A service's default
// base model is keyed by the service's name and its other models (LoRA
// adapters, other bases) by <name>:<id>. It returns the models found, the
// default (the first service with a base model), and the first error; a
// service that fails is skipped. maxTokens is each reply's cap (0 picks one
// from the model, see ReplyCap).
func Discover(ctx context.Context, order []string, srcs map[string]chatmodel.Service, maxTokens int) (map[string]agent.ModelConfig, string, error) {
	models := map[string]agent.ModelConfig{}
	def := ""
	var firstErr error
	for _, name := range order {
		list, err := ListModels(ctx, srcs[name])
		if err != nil {
			if firstErr == nil {
				firstErr = fmt.Errorf("%s: %w", name, err)
			}
			continue
		}
		// The service's default base model is <name>; other models are
		// <name>:<id>.
		baseKey := ""
		for _, m := range list {
			if m.BaseModel == "" && (baseKey == "" || m.IsDefault) {
				baseKey = m.ID
			}
		}
		for _, m := range list {
			key := name + ":" + m.ID
			if m.ID == baseKey {
				key = name
			}
			models[key] = agent.ModelConfig{
				Provider:      "chat_model",
				Model:         m.ID,
				ContextWindow: m.ContextLength,
				MaxTokens:     ReplyCap(maxTokens, m),
				Client:        NewClient(srcs[name], m.ID),
			}
		}
		if def == "" && baseKey != "" {
			def = name
		}
	}
	return models, def, firstErr
}

// ReplyCap is the max_tokens for each reply: the configured value, else
// room for a thinking model to reason and still answer (32k, or a quarter
// of a smaller window), else 0 for the agent's default (8k).
func ReplyCap(configured int, m chatmodel.ModelInfo) int {
	switch {
	case configured > 0:
		return configured
	case m.SupportsReasoning:
		if m.ContextLength > 0 {
			return min(32768, m.ContextLength/4)
		}
		return 32768
	default:
		return 0
	}
}

// ListModels lists svc's models, with a 10s timeout.
func ListModels(ctx context.Context, svc chatmodel.Service) ([]chatmodel.ModelInfo, error) {
	if svc == nil {
		return nil, errors.New("not found")
	}
	lctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	list, err := svc.ListModels(lctx, nil)
	if err != nil {
		return nil, fmt.Errorf("listing models (still loading?): %w", err)
	}
	if len(list) == 0 {
		return nil, errors.New("serves no models")
	}
	return list, nil
}
