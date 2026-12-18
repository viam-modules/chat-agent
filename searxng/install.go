package searxng

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// uvVersion is fetched when uv is not on PATH.
const uvVersion = "0.13.15"

const pythonVersion = "3.12"

const repo = "https://github.com/searxng/searxng"

// installLayout changes when an existing virtualenv must be rebuilt.
const installLayout = "layout 1"

func dataDir() string {
	if d := os.Getenv("VIAM_MODULE_DATA"); d != "" {
		return d
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".chat-agent")
}

func venvDir() string         { return filepath.Join(dataDir(), "searxng-venv") }
func installedBin() string    { return filepath.Join(venvDir(), "bin", "searxng-run") }
func installedMarker() string { return filepath.Join(venvDir(), ".searxng-installed") }

func markerCurrent(ref string) bool {
	b, err := os.ReadFile(installedMarker())
	return err == nil && string(b) == installLayout+"\n"+ref+"\n"
}

func isExecutable(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir() && st.Mode()&0o111 != 0
}

// install builds the virtualenv and installs SearXNG from git, following
// SearXNG's own source install (build deps first, no build isolation).
func install(ctx context.Context, ref string, logf func(string, ...any)) (string, error) {
	uv, err := ensureUV(ctx, logf)
	if err != nil {
		return "", fmt.Errorf("getting uv: %w", err)
	}
	venv := venvDir()
	_ = os.Remove(installedMarker())
	_ = os.RemoveAll(venv)
	env := append(os.Environ(),
		"UV_CACHE_DIR="+filepath.Join(dataDir(), "uv-cache"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(dataDir(), "uv-python"),
	)
	run := func(args ...string) error {
		logf("running uv %s", strings.Join(args, " "))
		cmd := exec.CommandContext(ctx, uv, args...)
		cmd.Env = env
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("uv %s: %w: %s", args[0], err, tail(string(out), 2000))
		}
		return nil
	}
	py := filepath.Join(venv, "bin", "python")
	if err := run("venv", "--python", pythonVersion, "--managed-python", "--seed", venv); err != nil {
		return "", err
	}
	if err := run("pip", "install", "--python", py, "pip", "setuptools", "wheel", "pyyaml", "msgspec", "typing_extensions"); err != nil {
		return "", err
	}
	spec := "searxng @ git+" + repo
	if ref != "" {
		spec += "@" + ref
	}
	if err := run("pip", "install", "--python", py, "--no-build-isolation", spec); err != nil {
		return "", err
	}
	if !isExecutable(installedBin()) {
		return "", errors.New("searxng-run missing after install")
	}
	if err := os.WriteFile(installedMarker(), []byte(installLayout+"\n"+ref+"\n"), 0o644); err != nil {
		return "", err
	}
	return installedBin(), nil
}

func tail(s string, n int) string {
	if len(s) > n {
		return "…" + s[len(s)-n:]
	}
	return s
}

// ensureUV returns uv from PATH, or downloads it into the data directory.
func ensureUV(ctx context.Context, logf func(string, ...any)) (string, error) {
	if p, err := exec.LookPath("uv"); err == nil {
		return p, nil
	}
	dst := filepath.Join(dataDir(), "uv-"+uvVersion, "uv")
	if isExecutable(dst) {
		return dst, nil
	}
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	if arch == "" || runtime.GOOS != "linux" {
		return "", fmt.Errorf("no uv download for %s/%s; install uv", runtime.GOOS, runtime.GOARCH)
	}
	name := "uv-" + arch + "-unknown-linux-gnu"
	u := fmt.Sprintf("https://github.com/astral-sh/uv/releases/download/%s/%s.tar.gz", uvVersion, name)
	logf("downloading %s", u)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%s: %s", u, resp.Status)
	}
	gz, err := gzip.NewReader(resp.Body)
	if err != nil {
		return "", err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err != nil {
			return "", fmt.Errorf("uv binary not found in %s: %w", u, err)
		}
		if filepath.Base(h.Name) != "uv" || h.Typeflag != tar.TypeReg {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return "", err
		}
		f, err := os.OpenFile(dst+".tmp", os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o755)
		if err != nil {
			return "", err
		}
		if _, err := io.Copy(f, tr); err != nil {
			f.Close()
			return "", err
		}
		if err := f.Close(); err != nil {
			return "", err
		}
		return dst, os.Rename(dst+".tmp", dst)
	}
}
