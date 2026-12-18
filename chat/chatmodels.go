package chat

import (
	"context"
	"errors"
	"time"

	"github.com/viam-modules/chat-agent/agent/viammodel"
)

// Models come from the chat_models services (rdk:service:chat_model, e.g.
// viam:vllm:vllm) through the ChatModel API: ListModels gives each base
// model and LoRA adapter with its context length, and every model call
// goes through the service's Chat. The chat never talks to a model server
// itself. Discovery repeats in the background, so the chat works once the
// service finishes loading and picks up newly added adapters.

// refreshModels rediscovers the models and applies them to new sessions.
func (c *component) refreshModels(ctx context.Context) error {
	c.refreshMu.Lock() // one discovery at a time (background and create)
	defer c.refreshMu.Unlock()
	c.mu.Lock()
	order, maxTokens := c.cfg.ChatModels, c.cfg.MaxTokens
	c.mu.Unlock()
	models, def, err := viammodel.Discover(ctx, order, c.chatModels, maxTokens)
	c.mu.Lock()
	defer c.mu.Unlock()
	if err != nil {
		c.modelErr = err.Error()
	} else {
		c.modelErr = ""
	}
	if len(models) == 0 {
		if err == nil {
			err = errors.New("no models")
		}
		return err
	}
	if c.cfg.DefaultModel != "" {
		def = c.cfg.DefaultModel
	}
	c.models, c.defModel = models, def
	c.mgr.Reconfigure(c.cfg.agentConfig(c.mgr.Config().Tools, c.prompts, models, def, c.logger))
	return nil
}

// watchModels refreshes every 10s until models are found, then every 2m.
func (c *component) watchModels(ctx context.Context) {
	for {
		wait := 2 * time.Minute
		if err := c.refreshModels(ctx); err != nil {
			wait = 10 * time.Second
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
	}
}

func (c *component) haveModels() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.models) > 0
}
