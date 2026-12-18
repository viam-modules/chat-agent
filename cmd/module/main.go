// Package main is the Viam module entrypoint for viam:chat-agent.
package main

import (
	"go.viam.com/rdk/components/generic"
	"go.viam.com/rdk/module"
	"go.viam.com/rdk/resource"

	"github.com/viam-modules/chat-agent/chat"
	"github.com/viam-modules/chat-agent/searxng"
	"github.com/viam-modules/chat-agent/webapp"
)

func main() {
	module.ModularMain(
		resource.APIModel{API: generic.API, Model: chat.Model},
		resource.APIModel{API: generic.API, Model: webapp.Model},
		resource.APIModel{API: generic.API, Model: searxng.Model},
	)
}
