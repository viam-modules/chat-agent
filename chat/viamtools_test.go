package chat

import (
	"context"
	"strings"
	"sync"
	"testing"

	"go.viam.com/rdk/components/generic"
	toggleswitch "go.viam.com/rdk/components/switch"
	"go.viam.com/rdk/logging"
	"go.viam.com/rdk/resource"
)

type testSwitch struct {
	resource.Named
	resource.AlwaysRebuild
	resource.TriviallyCloseable
	pos uint32
}

func (s *testSwitch) SetPosition(_ context.Context, p uint32, _ map[string]any) error {
	s.pos = p
	return nil
}

func (s *testSwitch) GetPosition(context.Context, map[string]any) (uint32, error) { return s.pos, nil }

func (s *testSwitch) GetNumberOfPositions(context.Context, map[string]any) (uint32, []string, error) {
	return 2, []string{"off", "on"}, nil
}

func (s *testSwitch) DoCommand(context.Context, map[string]any) (map[string]any, error) {
	return nil, nil
}

type testGeneric struct {
	resource.Named
	resource.AlwaysRebuild
	resource.TriviallyCloseable
}

func (g *testGeneric) DoCommand(context.Context, map[string]any) (map[string]any, error) {
	return nil, nil
}

// testMachine is a robot plus a config store holding jobs.
type testMachine struct {
	mu  sync.Mutex
	res map[resource.Name]resource.Resource
	cfg map[string]any
}

func (m *testMachine) ResourceNames() []resource.Name {
	var out []resource.Name
	for n := range m.res {
		out = append(out, n)
	}
	return out
}

func (m *testMachine) ResourceByName(n resource.Name) (resource.Resource, error) {
	if r, ok := m.res[n]; ok {
		return r, nil
	}
	return nil, resource.NewNotFoundError(n)
}

func (m *testMachine) Load(context.Context) (map[string]any, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cfg, nil
}

func (m *testMachine) Save(_ context.Context, cfg map[string]any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cfg = cfg
	return nil
}

func TestSwitchAndJobTools(t *testing.T) {
	ctx := context.Background()
	sw := &testSwitch{Named: toggleswitch.Named("porch-light").AsNamed()}
	tm := &testMachine{
		res: map[resource.Name]resource.Resource{
			toggleswitch.Named("porch-light"): sw,
			generic.Named("chat"):             &testGeneric{Named: generic.Named("chat").AsNamed()},
		},
		cfg: map[string]any{"components": []any{}},
	}
	m := &Machine{Access: ViamFull, Logger: logging.NewTestLogger(t), Robot: tm, Config: tm, Self: "chat"}
	tools := toolMap(m.Tools())
	for _, n := range []string{"viam_set_switch", "viam_list_jobs", "viam_set_job", "viam_delete_job"} {
		if tools[n] == nil {
			t.Fatalf("missing tool %s", n)
		}
	}

	if _, err := tools["viam_set_switch"].Run(ctx, `{"name":"porch-light","position":1}`); err != nil || sw.pos != 1 {
		t.Fatalf("set_switch: pos %d, err %v", sw.pos, err)
	}
	if _, err := m.RunTool(ctx, "viam_set_switch", map[string]any{"name": "porch-light", "position": 0}); err != nil || sw.pos != 0 {
		t.Fatalf("RunTool: pos %d, err %v", sw.pos, err)
	}

	job := `{"name":"porch-off","schedule":"0 23 * * *","resource":"chat","command":{"command":"run_tool","tool":"viam_set_switch","args":{"name":"porch-light","position":0}}}`
	if _, err := tools["viam_set_job"].Run(ctx, job); err != nil {
		t.Fatal(err)
	}
	out, err := tools["viam_list_jobs"].Run(ctx, `{}`)
	if err != nil || !strings.Contains(out, "porch-off") || !strings.Contains(out, "0 23 * * *") {
		t.Fatalf("list_jobs = %q, %v", out, err)
	}

	// run_tool belongs to this chat component, not the switch.
	bad := strings.Replace(job, `"resource":"chat"`, `"resource":"porch-light"`, 1)
	if _, err := tools["viam_set_job"].Run(ctx, bad); err == nil {
		t.Fatal("run_tool job aimed at the switch was accepted")
	}
	if _, err := tools["viam_set_job"].Run(ctx, strings.Replace(job, "0 23 * * *", "23 23 23 23 23 23 23", 1)); err == nil {
		t.Fatal("bad schedule accepted")
	}

	if _, err := tools["viam_delete_job"].Run(ctx, `{"name":"porch-off"}`); err != nil {
		t.Fatal(err)
	}
	if jobs, _ := tm.cfg["jobs"].([]any); len(jobs) != 0 {
		t.Fatalf("jobs after delete: %v", tm.cfg["jobs"])
	}
}

func TestValidSchedule(t *testing.T) {
	for _, s := range []string{"0 23 * * *", "30 8 * * 6", "0 0 9 * * 1-5", "15m", "continuous"} {
		if err := ValidSchedule(s); err != nil {
			t.Errorf("ValidSchedule(%q) = %v", s, err)
		}
	}
	for _, s := range []string{"", "every day", "61 * * * *", "* * *"} {
		if ValidSchedule(s) == nil {
			t.Errorf("ValidSchedule(%q) accepted", s)
		}
	}
}
