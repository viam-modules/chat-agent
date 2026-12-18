package chat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"

	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
	"go.viam.com/rdk/robot"
	"go.viam.com/rdk/robot/client"
	rutils "go.viam.com/rdk/utils"
	"go.viam.com/utils/rpc"

	"github.com/viam-modules/chat-agent/agent"
	"github.com/viam-modules/chat-agent/agent/llm"
)

// Viam access levels for the agent's machine tools.
const (
	ViamOff  = "off"
	ViamRead = "read" // list resources and read sensors
	ViamFull = "full" // also DoCommand on any resource
)

// Machine gives the agent tools over the Viam machine the chat component
// runs on, through a robot client built from the module's environment.
type Machine struct {
	Access string
	Logger logging.Logger
	// Robot, if set, is used instead of dialing (tests).
	Robot MachineAPI

	mu   sync.Mutex
	dial MachineAPI
}

// MachineAPI is the part of robot.Robot the tools use.
type MachineAPI interface {
	ResourceNames() []resource.Name
	ResourceByName(resource.Name) (resource.Resource, error)
}

var _ MachineAPI = robot.Robot(nil)

func (m *Machine) robot(ctx context.Context) (MachineAPI, error) {
	if m.Robot != nil {
		return m.Robot, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.dial != nil {
		return m.dial, nil
	}
	host, id, key := os.Getenv(rutils.MachineFQDNEnvVar), os.Getenv(rutils.APIKeyIDEnvVar), os.Getenv(rutils.APIKeyEnvVar)
	if host == "" || id == "" || key == "" {
		return nil, errors.New("this chat component is not running under viam-server, so there is no machine to talk to")
	}
	r, err := client.New(ctx, host, m.Logger, client.WithDialOptions(rpc.WithEntityCredentials(id,
		rpc.Credentials{Type: rpc.CredentialsTypeAPIKey, Payload: key})))
	if err != nil {
		return nil, fmt.Errorf("connecting to the machine: %w", err)
	}
	m.dial = r
	return r, nil
}

// Close drops the machine connection.
func (m *Machine) Close(ctx context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if c, ok := m.dial.(interface{ Close(context.Context) error }); ok {
		m.dial = nil
		return c.Close(ctx)
	}
	return nil
}

func (m *Machine) resource(ctx context.Context, name string) (resource.Resource, error) {
	r, err := m.robot(ctx)
	if err != nil {
		return nil, err
	}
	for _, n := range r.ResourceNames() {
		if n.ShortName() == name || n.Name == name {
			return r.ResourceByName(n)
		}
	}
	return nil, fmt.Errorf("no resource named %q (use viam_list_resources)", name)
}

// Tools returns the machine tools for the access level.
func (m *Machine) Tools() []*agent.Tool {
	if m.Access == ViamOff || m.Access == "" {
		return nil
	}
	tools := []*agent.Tool{
		{
			Def: llm.Tool{
				Name:        "viam_list_resources",
				Description: "List the components and services on the user's Viam machine (robot), with each one's API, e.g. rdk:component:sensor.",
				Parameters:  agent.Object(map[string]any{"api": agent.String("only resources whose API contains this, e.g. sensor or camera")}),
			},
			ReadOnly: true,
			Run:      m.list,
		},
		{
			Def: llm.Tool{
				Name:        "viam_get_readings",
				Description: "Read a sensor-like resource on the Viam machine (sensor, movement sensor, power sensor, encoder, and others with readings).",
				Parameters:  agent.Object(map[string]any{"name": agent.String("resource name")}, "name"),
			},
			ReadOnly: true,
			Run:      m.readings,
		},
	}
	if m.Access == ViamFull {
		tools = append(tools, &agent.Tool{
			Def: llm.Tool{
				Name: "viam_do_command",
				Description: "Send a DoCommand to any resource on the Viam machine and return its answer. This can change things or move hardware: " +
					"only do it when the user asked for it. command is the JSON object the resource expects, often {\"command\": \"...\", ...}.",
				Parameters: agent.Object(map[string]any{
					"name":    agent.String("resource name"),
					"command": map[string]any{"type": "object", "description": "the DoCommand payload"},
				}, "name", "command"),
			},
			Run: m.doCommand,
		})
	}
	return tools
}

func (m *Machine) list(ctx context.Context, args string) (string, error) {
	var a struct {
		API string `json:"api"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	r, err := m.robot(ctx)
	if err != nil {
		return "", err
	}
	var lines []string
	for _, n := range r.ResourceNames() {
		api := n.API.String()
		if strings.HasPrefix(api, "rdk-internal:") {
			continue
		}
		if a.API != "" && !strings.Contains(api, a.API) {
			continue
		}
		lines = append(lines, n.ShortName()+" ("+api+")")
	}
	sort.Strings(lines)
	if len(lines) == 0 {
		return "No matching resources.", nil
	}
	return strings.Join(lines, "\n"), nil
}

func (m *Machine) readings(ctx context.Context, args string) (string, error) {
	var a struct {
		Name string `json:"name"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	res, err := m.resource(ctx, a.Name)
	if err != nil {
		return "", err
	}
	s, ok := res.(resource.Sensor)
	if !ok {
		return "", fmt.Errorf("%s has no readings; try viam_do_command if you have access", a.Name)
	}
	out, err := s.Readings(ctx, nil)
	if err != nil {
		return "", err
	}
	return dump(out), nil
}

func (m *Machine) doCommand(ctx context.Context, args string) (string, error) {
	var a struct {
		Name    string          `json:"name"`
		Command json.RawMessage `json:"command"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	raw := a.Command
	var str string
	if json.Unmarshal(raw, &str) == nil {
		raw = []byte(str) // some models send the payload as a JSON string
	}
	var cmd map[string]any
	if err := json.Unmarshal(raw, &cmd); err != nil || cmd == nil {
		return "", errors.New("command must be a JSON object")
	}
	res, err := m.resource(ctx, a.Name)
	if err != nil {
		return "", err
	}
	out, err := res.DoCommand(ctx, cmd)
	if err != nil {
		return "", err
	}
	return dump(out), nil
}
