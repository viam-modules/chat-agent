package chat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/robfig/cron/v3"
	"go.viam.com/rdk/app"
	toggleswitch "go.viam.com/rdk/components/switch"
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
	ViamRead = "read" // list resources, read sensors and switches, list scheduled jobs
	ViamFull = "full" // also DoCommand, set switches, and add/remove scheduled jobs
)

// Machine gives the agent tools over the Viam machine the chat component
// runs on, through a robot client built from the module's environment.
type Machine struct {
	Access string
	// Switches are the only switches the agent may set when Access is not
	// ViamFull. ViamFull may set any switch.
	Switches []string
	Logger   logging.Logger
	// Robot, if set, is used instead of dialing (tests, simulations).
	Robot MachineAPI
	// Config, if set, is used instead of the machine part's config in
	// Viam's cloud (tests, simulations). It holds the scheduled jobs.
	Config ConfigStore
	// Self is this chat component's name. Scheduled jobs that need a tool
	// with arguments (e.g. setting a switch) call its run_tool DoCommand.
	Self string

	mu   sync.Mutex
	dial MachineAPI
	app  ConfigStore
}

// MachineAPI is the part of robot.Robot the tools use.
type MachineAPI interface {
	ResourceNames() []resource.Name
	ResourceByName(resource.Name) (resource.Resource, error)
}

var _ MachineAPI = robot.Robot(nil)

// ConfigStore reads and writes the machine part's JSON config.
type ConfigStore interface {
	Load(ctx context.Context) (map[string]any, error)
	Save(ctx context.Context, cfg map[string]any) error
}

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

func (m *Machine) config() (ConfigStore, error) {
	if m.Config != nil {
		return m.Config, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.app == nil {
		part := os.Getenv(rutils.MachinePartIDEnvVar)
		if part == "" || os.Getenv(rutils.APIKeyEnvVar) == "" {
			return nil, errors.New("this chat component is not running under viam-server, so it can't reach the machine's config")
		}
		m.app = &appConfig{part: part, logger: m.Logger}
	}
	return m.app, nil
}

// Close drops the machine connection.
func (m *Machine) Close(ctx context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if a, ok := m.app.(*appConfig); ok {
		a.close()
	}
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
	var tools []*agent.Tool
	switch m.Access {
	case ViamFull:
		return append(m.readTools(), m.fullTools()...)
	case ViamRead:
		tools = m.readTools()
	}
	if len(m.Switches) > 0 {
		name := agent.String("switch name")
		name["enum"] = m.Switches
		tools = append(tools, m.setSwitchTool(name))
	}
	return tools
}

// setSwitchTool is viam_set_switch, with the schema of its name argument.
func (m *Machine) setSwitchTool(name map[string]any) *agent.Tool {
	return &agent.Tool{
		Def: llm.Tool{
			Name: "viam_set_switch",
			Description: "Set a switch on the Viam machine (rdk:component:switch, e.g. a light, plug, or relay) to a position. " +
				"Two-position switches are usually 0 = off and 1 = on. The result shows the switch's position and position labels.",
			Parameters: agent.Object(map[string]any{
				"name":     name,
				"position": agent.Integer("position to set, from 0"),
			}, "name", "position"),
		},
		Run: m.setSwitch,
	}
}

func (m *Machine) readTools() []*agent.Tool {
	return []*agent.Tool{
		{
			Def: llm.Tool{
				Name:        "viam_list_resources",
				Description: "List the components and services on the user's Viam machine (robot), with each one's API, e.g. rdk:component:sensor.",
				Parameters:  agent.Object(map[string]any{"api": agent.String("only resources whose API contains this, e.g. sensor or switch")}),
			},
			ReadOnly: true,
			Run:      m.list,
		},
		{
			Def: llm.Tool{
				Name: "viam_get_readings",
				Description: "Read a resource on the Viam machine: a sensor-like resource's readings (sensor, movement sensor, power sensor, ...), " +
					"or a switch's current position and its position labels.",
				Parameters: agent.Object(map[string]any{"name": agent.String("resource name")}, "name"),
			},
			ReadOnly: true,
			Run:      m.readings,
		},
		{
			Def: llm.Tool{
				Name: "viam_list_jobs",
				Description: "List the scheduled jobs in the Viam machine's config. Each job calls a method on a resource on a schedule " +
					"(cron in the machine's local time, a Go duration like 30s or 1h, or continuous).",
				Parameters: agent.Object(map[string]any{}),
			},
			ReadOnly: true,
			Run:      m.listJobs,
		},
	}
}

func (m *Machine) fullTools() []*agent.Tool {
	self := m.Self
	if self == "" {
		self = "chat"
	}
	return []*agent.Tool{
		m.setSwitchTool(agent.String("switch name")),
		{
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
		},
		{
			Def: llm.Tool{
				Name: "viam_set_job",
				Description: "Add a scheduled job to the Viam machine's config, or replace the job with the same name. viam-server runs it on the schedule. " +
					"schedule is a cron expression in the machine's local time (5 fields, or 6 with seconds first: \"0 7 * * 1-5\" is 7:00 on weekdays), " +
					"a Go duration (\"30s\", \"15m\", \"2h\"), or \"continuous\". method is a method that takes no arguments (GetReadings, Stop, ...) " +
					"or DoCommand with command. To schedule something that needs arguments, such as turning a switch on, use resource \"" + self +
					"\", method DoCommand, and command {\"command\": \"run_tool\", \"tool\": \"viam_set_switch\", \"args\": {\"name\": \"porch-light\", \"position\": 1}}; " +
					"any viam_* tool works this way.",
				Parameters: agent.Object(map[string]any{
					"name":     agent.String("job name, short and descriptive, e.g. porch-light-on-weekdays"),
					"schedule": agent.String("cron expression, Go duration, or continuous"),
					"resource": agent.String("resource the job calls"),
					"method":   agent.String("method to call (default DoCommand)"),
					"command":  map[string]any{"type": "object", "description": "the DoCommand payload, for method DoCommand"},
				}, "name", "schedule", "resource"),
			},
			Run: m.setJob,
		},
		{
			Def: llm.Tool{
				Name:        "viam_delete_job",
				Description: "Remove a scheduled job from the Viam machine's config by name.",
				Parameters:  agent.Object(map[string]any{"name": agent.String("job name")}, "name"),
			},
			Run: m.deleteJob,
		},
	}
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
	if sw, ok := res.(toggleswitch.Switch); ok {
		return switchState(ctx, a.Name, sw)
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

func switchState(ctx context.Context, name string, sw toggleswitch.Switch) (string, error) {
	pos, err := sw.GetPosition(ctx, nil)
	if err != nil {
		return "", err
	}
	out := map[string]any{"switch": name, "position": pos}
	if n, labels, err := sw.GetNumberOfPositions(ctx, nil); err == nil {
		out["number_of_positions"] = n
		if len(labels) > 0 {
			out["labels"] = labels
			if int(pos) < len(labels) {
				out["position_label"] = labels[pos]
			}
		}
	}
	return dump(out), nil
}

func (m *Machine) setSwitch(ctx context.Context, args string) (string, error) {
	var a struct {
		Name     string `json:"name"`
		Position *int   `json:"position"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	if a.Position == nil || *a.Position < 0 {
		return "", errors.New("position is required (0 or more)")
	}
	if m.Access != ViamFull && !slices.Contains(m.Switches, a.Name) {
		return "", fmt.Errorf("this chat may not set %q; it may set only: %s", a.Name, strings.Join(m.Switches, ", "))
	}
	res, err := m.resource(ctx, a.Name)
	if err != nil {
		return "", err
	}
	sw, ok := res.(toggleswitch.Switch)
	if !ok {
		return "", fmt.Errorf("%s is not a switch; use viam_do_command for other resources", a.Name)
	}
	if n, _, err := sw.GetNumberOfPositions(ctx, nil); err == nil && n > 0 && uint32(*a.Position) >= n { //nolint:gosec // checked >= 0
		return "", fmt.Errorf("%s has %d positions (0 to %d)", a.Name, n, n-1)
	}
	if err := sw.SetPosition(ctx, uint32(*a.Position), nil); err != nil { //nolint:gosec // checked >= 0
		return "", err
	}
	return switchState(ctx, a.Name, sw)
}

// commandObject decodes a DoCommand payload, which some models send as a
// JSON string instead of an object.
func commandObject(raw json.RawMessage) (map[string]any, error) {
	var str string
	if json.Unmarshal(raw, &str) == nil {
		raw = []byte(str)
	}
	var cmd map[string]any
	if err := json.Unmarshal(raw, &cmd); err != nil || cmd == nil {
		return nil, errors.New("command must be a JSON object")
	}
	return cmd, nil
}

func (m *Machine) doCommand(ctx context.Context, args string) (string, error) {
	var a struct {
		Name    string          `json:"name"`
		Command json.RawMessage `json:"command"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	cmd, err := commandObject(a.Command)
	if err != nil {
		return "", err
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

// RunTool runs one of the machine tools by name, for the chat
// component's run_tool DoCommand (which scheduled jobs call).
func (m *Machine) RunTool(ctx context.Context, name string, args map[string]any) (string, error) {
	if !strings.HasPrefix(name, "viam_") {
		return "", fmt.Errorf("run_tool runs only viam_* tools, not %q", name)
	}
	for _, t := range m.Tools() {
		if t.Def.Name == name {
			b, err := json.Marshal(args)
			if err != nil {
				return "", err
			}
			return t.Run(ctx, string(b))
		}
	}
	return "", fmt.Errorf("no tool %q at viam_access %q", name, m.Access)
}

// jobs returns the config's jobs list.
func jobsOf(cfg map[string]any) []map[string]any {
	list, _ := cfg["jobs"].([]any)
	out := make([]map[string]any, 0, len(list))
	for _, j := range list {
		if jm, ok := j.(map[string]any); ok {
			out = append(out, jm)
		}
	}
	return out
}

func setJobs(cfg map[string]any, jobs []map[string]any) {
	if len(jobs) == 0 {
		delete(cfg, "jobs")
		return
	}
	list := make([]any, len(jobs))
	for i, j := range jobs {
		list[i] = j
	}
	cfg["jobs"] = list
}

func (m *Machine) listJobs(ctx context.Context, _ string) (string, error) {
	store, err := m.config()
	if err != nil {
		return "", err
	}
	cfg, err := store.Load(ctx)
	if err != nil {
		return "", err
	}
	jobs := jobsOf(cfg)
	if len(jobs) == 0 {
		return "No scheduled jobs.", nil
	}
	return dump(jobs), nil
}

var cronParser = cron.NewParser(cron.SecondOptional | cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow | cron.Descriptor)

// ValidSchedule checks a job schedule the way viam-server reads it.
func ValidSchedule(s string) error {
	s = strings.TrimSpace(s)
	if strings.EqualFold(s, "continuous") {
		return nil
	}
	if d, err := time.ParseDuration(s); err == nil {
		if d <= 0 {
			return errors.New("duration schedules must be positive")
		}
		return nil
	}
	if n := len(strings.Fields(s)); n != 5 && n != 6 {
		return fmt.Errorf("schedule %q is not a Go duration (30s, 15m, 2h), \"continuous\", or a 5- or 6-field cron expression", s)
	}
	if _, err := cronParser.Parse(s); err != nil {
		return fmt.Errorf("bad cron expression %q: %w", s, err)
	}
	return nil
}

func (m *Machine) setJob(ctx context.Context, args string) (string, error) {
	var a struct {
		Name     string          `json:"name"`
		Schedule string          `json:"schedule"`
		Resource string          `json:"resource"`
		Method   string          `json:"method"`
		Command  json.RawMessage `json:"command"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	a.Name, a.Schedule, a.Resource, a.Method = strings.TrimSpace(a.Name), strings.TrimSpace(a.Schedule), strings.TrimSpace(a.Resource), strings.TrimSpace(a.Method)
	if a.Name == "" || a.Resource == "" {
		return "", errors.New("name and resource are required")
	}
	if err := ValidSchedule(a.Schedule); err != nil {
		return "", err
	}
	if a.Method == "" {
		a.Method = "DoCommand"
	}
	job := map[string]any{"name": a.Name, "schedule": a.Schedule, "resource": a.Resource, "method": a.Method}
	if a.Method == "DoCommand" {
		if len(a.Command) == 0 || string(a.Command) == "null" {
			return "", errors.New("method DoCommand needs command")
		}
		cmd, err := commandObject(a.Command)
		if err != nil {
			return "", err
		}
		self := m.Self
		if self == "" {
			self = "chat"
		}
		if cmd["command"] == "run_tool" && a.Resource != self {
			return "", fmt.Errorf(`run_tool is this chat component's DoCommand, so the job's resource must be %q, not %q`, self, a.Resource)
		}
		if a.Resource == self {
			if err := m.checkRunTool(cmd); err != nil {
				return "", err
			}
		}
		job["command"] = cmd
	}
	if _, err := m.resource(ctx, a.Resource); err != nil {
		return "", err
	}
	store, err := m.config()
	if err != nil {
		return "", err
	}
	cfg, err := store.Load(ctx)
	if err != nil {
		return "", err
	}
	jobs := jobsOf(cfg)
	verb := "added"
	replaced := false
	for i, j := range jobs {
		if j["name"] == a.Name {
			if lc, ok := j["log_configuration"]; ok {
				job["log_configuration"] = lc
			}
			jobs[i], replaced, verb = job, true, "replaced"
			break
		}
	}
	if !replaced {
		jobs = append(jobs, job)
	}
	setJobs(cfg, jobs)
	if err := store.Save(ctx, cfg); err != nil {
		return "", err
	}
	return fmt.Sprintf("Job %s %s:\n%s", a.Name, verb, dump(job)), nil
}

// checkRunTool validates a scheduled run_tool payload for this component.
func (m *Machine) checkRunTool(cmd map[string]any) error {
	if cmd["command"] != "run_tool" {
		return nil
	}
	name, _ := cmd["tool"].(string)
	if _, ok := cmd["args"].(map[string]any); !ok {
		return errors.New(`run_tool needs "args", an object of the tool's arguments`)
	}
	for _, t := range m.Tools() {
		if t.Def.Name == name {
			return nil
		}
	}
	return fmt.Errorf("run_tool: no tool %q", name)
}

func (m *Machine) deleteJob(ctx context.Context, args string) (string, error) {
	var a struct {
		Name string `json:"name"`
	}
	if err := llm.ParseArgs(args, &a); err != nil {
		return "", err
	}
	store, err := m.config()
	if err != nil {
		return "", err
	}
	cfg, err := store.Load(ctx)
	if err != nil {
		return "", err
	}
	jobs := jobsOf(cfg)
	var names []string
	for i, j := range jobs {
		if j["name"] == a.Name {
			setJobs(cfg, append(jobs[:i:i], jobs[i+1:]...))
			if err := store.Save(ctx, cfg); err != nil {
				return "", err
			}
			return "Deleted job " + a.Name + ".", nil
		}
		n, _ := j["name"].(string)
		names = append(names, n)
	}
	if len(names) == 0 {
		return "", fmt.Errorf("no job named %q; there are no scheduled jobs", a.Name)
	}
	return "", fmt.Errorf("no job named %q; jobs: %s", a.Name, strings.Join(names, ", "))
}

// appConfig reads and writes this machine part's config through Viam's
// cloud API, with the machine's own API key from the module environment.
type appConfig struct {
	part   string
	logger logging.Logger

	mu     sync.Mutex
	client *app.ViamClient
}

func (a *appConfig) app(ctx context.Context) (*app.AppClient, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.client == nil {
		logger := a.logger
		if logger == nil {
			logger = logging.NewLogger("viam-app")
		}
		c, err := app.CreateViamClientFromEnvVars(ctx, nil, logger)
		if err != nil {
			return nil, fmt.Errorf("connecting to Viam's cloud: %w", err)
		}
		a.client = c
	}
	return a.client.AppClient(), nil
}

func (a *appConfig) close() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.client != nil {
		_ = a.client.Close()
		a.client = nil
	}
}

func (a *appConfig) Load(ctx context.Context) (map[string]any, error) {
	c, err := a.app(ctx)
	if err != nil {
		return nil, err
	}
	_, js, err := c.GetRobotPart(ctx, a.part)
	if err != nil {
		return nil, fmt.Errorf("reading the machine config: %w", err)
	}
	cfg := map[string]any{}
	if err := json.Unmarshal([]byte(js), &cfg); err != nil {
		return nil, fmt.Errorf("reading the machine config: %w", err)
	}
	return cfg, nil
}

func (a *appConfig) Save(ctx context.Context, cfg map[string]any) error {
	c, err := a.app(ctx)
	if err != nil {
		return err
	}
	part, _, err := c.GetRobotPart(ctx, a.part)
	if err != nil {
		return fmt.Errorf("reading the machine part: %w", err)
	}
	if _, err := c.UpdateRobotPart(ctx, a.part, part.Name, cfg); err != nil {
		return fmt.Errorf("saving the machine config (the machine's API key may not be allowed to edit it): %w", err)
	}
	return nil
}
