// Package loopbackproc provides a shared supervised loopback HTTP child-process
// shell for modality sidecars (whispercli, qwen3asr, kokoro, neuralvad) — R7.
//
// Each modality keeps its own HTTP client protocol and error types while
// delegating port reservation, stderr draining, /health polling, exit watching,
// generation tracking, and SIGTERM→SIGKILL teardown here.
package loopbackproc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ollama/ollama/envconfig"
)

// ErrNotRunning is returned by Wait when no process has been started.
var ErrNotRunning = errors.New("loopback process is not running")

// ErrRetired is returned by Wait after the process has been retired/closed.
var ErrRetired = errors.New("loopback process retired")

// Config configures one loopback HTTP subprocess lifecycle.
type Config struct {
	// Name labels error messages (e.g. "whisper-server", "kokoro").
	Name string
	// HealthTimeout is how long waitReady polls /health before failing start.
	// Defaults to 2 minutes when <= 0.
	HealthTimeout time.Duration
	// HealthClient performs /health probes. Defaults to a 200ms-timeout client.
	HealthClient *http.Client
	// HealthCheck reports whether a 200 /health body means the child is ready.
	// Defaults to StatusOKHealthCheck ({"status":"ok"}).
	HealthCheck func(body []byte) bool
	// PollInterval is the delay between /health attempts. Defaults to 50ms.
	PollInterval time.Duration
	// Grace is how long Kill waits after SIGTERM before SIGKILL. Defaults to 2s.
	Grace time.Duration
	// DetachStartCtx, when true, ignores caller ctx cancellation during /health
	// polling so a cancelled client request does not tear down a cold boot.
	DetachStartCtx bool
	// MaxStderrBytes caps captured stderr bytes while still draining the pipe.
	// Defaults to 4096.
	MaxStderrBytes int
}

// StatusOKHealthCheck accepts JSON bodies with {"status":"ok"}.
func StatusOKHealthCheck(body []byte) bool {
	var parsed struct {
		Status string `json:"status"`
	}
	return json.Unmarshal(body, &parsed) == nil && parsed.Status == "ok"
}

// Process manages a single loopback HTTP child process with generation-guarded
// restarts and bounded stderr capture.
type Process struct {
	cfg Config

	mu        sync.Mutex
	cmd       *exec.Cmd
	baseURL   string
	ready     chan struct{}
	done      chan struct{}
	startErr  error
	waitErr   error
	retired   bool
	everReady bool
	gen       int
	errBuf    *LimitWriter
}

// New constructs an idle Process with defaults applied.
func New(cfg Config) *Process {
	if cfg.Name == "" {
		cfg.Name = "loopback-server"
	}
	if cfg.HealthTimeout <= 0 {
		cfg.HealthTimeout = 2 * time.Minute
	}
	if cfg.HealthClient == nil {
		cfg.HealthClient = &http.Client{Timeout: 200 * time.Millisecond}
	}
	if cfg.HealthCheck == nil {
		cfg.HealthCheck = StatusOKHealthCheck
	}
	if cfg.PollInterval <= 0 {
		cfg.PollInterval = 50 * time.Millisecond
	}
	if cfg.Grace <= 0 {
		cfg.Grace = 2 * time.Second
	}
	if cfg.MaxStderrBytes <= 0 {
		cfg.MaxStderrBytes = 4096
	}
	return &Process{
		cfg:    cfg,
		errBuf: NewLimitWriter(cfg.MaxStderrBytes),
	}
}

// ReservePort allocates an ephemeral loopback TCP port and releases it so the
// child can bind it.
func ReservePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port, nil
}

// Start reserves a loopback port, calls buildCmd(port), starts the process,
// drains stderr, and begins /health polling in the background.
func (p *Process) Start(ctx context.Context, buildCmd func(port int) (*exec.Cmd, error)) error {
	port, err := ReservePort()
	if err != nil {
		return err
	}
	cmd, err := buildCmd(port)
	if err != nil {
		return err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}
	if cmd.Stdout == nil {
		cmd.Stdout = io.Discard
	}
	if err := cmd.Start(); err != nil {
		return err
	}

	ready := make(chan struct{})
	done := make(chan struct{})
	p.mu.Lock()
	p.gen++
	gen := p.gen
	p.cmd = cmd
	p.baseURL = fmt.Sprintf("http://127.0.0.1:%d", port)
	p.ready = ready
	p.done = done
	p.startErr = nil
	p.waitErr = nil
	p.errBuf.Reset()
	p.mu.Unlock()

	go io.Copy(p.errBuf, stderr)
	pollCtx := ctx
	if p.cfg.DetachStartCtx || pollCtx == nil {
		pollCtx = context.Background()
	}
	go p.waitReady(pollCtx, ready, gen)
	go p.watchExit(cmd, ready, done, gen)
	return nil
}

func (p *Process) watchExit(cmd *exec.Cmd, ready, done chan struct{}, gen int) {
	err := cmd.Wait()
	p.mu.Lock()
	if p.gen == gen {
		p.waitErr = err
		if p.cmd == cmd {
			p.cmd = nil
		}
		select {
		case <-ready:
			if p.startErr == nil && !p.retired {
				p.startErr = fmt.Errorf("%s exited: %v", p.cfg.Name, err)
			}
		default:
			if p.startErr == nil {
				if err != nil {
					p.startErr = fmt.Errorf("%s exited before ready: %w: %s", p.cfg.Name, err, p.Stderr())
				} else {
					p.startErr = fmt.Errorf("%s exited before ready: %s", p.cfg.Name, p.Stderr())
				}
			}
			close(ready)
		}
	}
	p.mu.Unlock()
	close(done)
}

func (p *Process) waitReady(ctx context.Context, ready chan struct{}, gen int) {
	defer func() {
		p.mu.Lock()
		if p.gen != gen {
			p.mu.Unlock()
			return
		}
		select {
		case <-ready:
		default:
			close(ready)
		}
		failed := p.startErr != nil
		cmd := p.cmd
		p.mu.Unlock()
		if failed {
			SignalTerm(cmd)
		}
	}()
	deadline := time.Now().Add(p.cfg.HealthTimeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	for {
		p.mu.Lock()
		if p.gen != gen {
			p.mu.Unlock()
			return
		}
		base := p.baseURL
		client := p.cfg.HealthClient
		p.mu.Unlock()

		if ctx.Err() != nil {
			p.failStart(ready, gen, ctx.Err())
			return
		}
		if time.Now().After(deadline) {
			p.failStart(ready, gen, fmt.Errorf("%s health timed out: %s", p.cfg.Name, p.Stderr()))
			return
		}
		reqCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, base+"/health", nil)
		if err != nil {
			cancel()
			p.failStart(ready, gen, err)
			return
		}
		res, err := client.Do(req)
		cancel()
		if err == nil {
			body, _ := io.ReadAll(io.LimitReader(res.Body, 256))
			_ = res.Body.Close()
			if res.StatusCode == http.StatusOK && p.cfg.HealthCheck(body) {
				p.mu.Lock()
				if p.gen == gen {
					p.everReady = true
					select {
					case <-ready:
					default:
						close(ready)
					}
				}
				p.mu.Unlock()
				return
			}
		}
		if p.cfg.DetachStartCtx {
			time.Sleep(p.cfg.PollInterval)
			continue
		}
		select {
		case <-ctx.Done():
			p.failStart(ready, gen, ctx.Err())
			return
		case <-time.After(p.cfg.PollInterval):
		}
	}
}

func (p *Process) failStart(ready chan struct{}, gen int, err error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.gen != gen {
		return
	}
	if p.startErr == nil {
		p.startErr = err
	}
	select {
	case <-ready:
	default:
		close(ready)
	}
}

// Wait blocks until the child answers /health, fails to start, or ctx expires.
func (p *Process) Wait(ctx context.Context) error {
	if p == nil {
		return ErrNotRunning
	}
	p.mu.Lock()
	ready := p.ready
	p.mu.Unlock()
	if ready == nil {
		return ErrNotRunning
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-ready:
		p.mu.Lock()
		defer p.mu.Unlock()
		if p.retired {
			return ErrRetired
		}
		return p.startErr
	}
}

// Ready is true when /health succeeded and the process is still up and not retired.
func (p *Process) Ready() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	ready := p.ready
	p.mu.Unlock()
	if ready == nil {
		return false
	}
	select {
	case <-ready:
	default:
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.startErr == nil && !p.retired && p.cmd != nil
}

// EverReady is true once at least one generation has passed /health.
func (p *Process) EverReady() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.everReady
}

// ResetEverReady clears the ever-ready latch (used before a manual restart).
func (p *Process) ResetEverReady() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.everReady = false
	p.mu.Unlock()
}

// BaseURL returns the current loopback base URL (e.g. "http://127.0.0.1:12345").
func (p *Process) BaseURL() string {
	if p == nil {
		return ""
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.baseURL
}

// Cmd returns the current child *exec.Cmd and its exit channel (for tests/supervision).
func (p *Process) Cmd() (*exec.Cmd, <-chan struct{}) {
	if p == nil {
		return nil, nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.cmd, p.done
}

// Loading is true while the child is still starting and has not failed or retired.
func (p *Process) Loading() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.retired || p.cmd == nil {
		return false
	}
	ready := p.ready
	if ready == nil {
		return true
	}
	select {
	case <-ready:
		return false
	default:
		return true
	}
}

// Retired is true after Close/Retire has been called.
func (p *Process) Retired() bool {
	if p == nil {
		return true
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.retired
}

// Snapshot returns the current baseURL and whether the process is alive & not retired.
func (p *Process) Snapshot() (baseURL string, alive bool, retired bool) {
	if p == nil {
		return "", false, true
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.baseURL, p.cmd != nil && !p.retired, p.retired
}

// MarkDown records a fatal connection error and sends SIGTERM to the running child.
func (p *Process) MarkDown(err error) {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.startErr == nil {
		p.startErr = err
	}
	cmd := p.cmd
	p.cmd = nil
	p.mu.Unlock()
	SignalTerm(cmd)
}

// Kill stops the current child (SIGTERM then SIGKILL after Grace) without retiring.
func (p *Process) Kill() {
	if p == nil {
		return
	}
	p.mu.Lock()
	cmd := p.cmd
	done := p.done
	p.cmd = nil
	p.mu.Unlock()
	SignalTerm(cmd)
	if done == nil {
		return
	}
	select {
	case <-done:
	case <-time.After(p.cfg.Grace):
		if cmd != nil && cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		<-done
	}
}

// Close marks the process retired, unblocks any Wait callers, and kills the child.
func (p *Process) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.retired = true
	if p.startErr == nil {
		p.startErr = fmt.Errorf("%s closed", p.cfg.Name)
	}
	ready := p.ready
	if ready != nil {
		select {
		case <-ready:
		default:
			close(ready)
		}
	}
	p.mu.Unlock()
	p.Kill()
}

// Stderr returns the captured stderr prefix trimmed of whitespace.
func (p *Process) Stderr() string {
	if p == nil || p.errBuf == nil {
		return ""
	}
	return p.errBuf.String()
}

// SignalTerm sends SIGTERM to cmd when it has a live Process handle.
func SignalTerm(cmd *exec.Cmd) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
}

// LimitWriter stores up to max bytes and always reports len(p) consumed so
// io.Copy keeps draining the child's stderr pipe and never deadlocks the child.
type LimitWriter struct {
	mu  sync.Mutex
	buf bytes.Buffer
	max int
}

// NewLimitWriter creates a LimitWriter retaining up to max bytes.
func NewLimitWriter(max int) *LimitWriter {
	return &LimitWriter{max: max}
}

func (w *LimitWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.buf.Len() < w.max {
		remain := w.max - w.buf.Len()
		chunk := p
		if len(chunk) > remain {
			chunk = chunk[:remain]
		}
		_, _ = w.buf.Write(chunk)
	}
	return len(p), nil
}

// Reset clears captured bytes.
func (w *LimitWriter) Reset() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.buf.Reset()
}

// String returns the captured stderr trimmed of whitespace.
func (w *LimitWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return strings.TrimSpace(w.buf.String())
}

// FilterEnv returns a copy of env with any KEY=... entry matching drop removed.
func FilterEnv(env []string, drop ...string) []string {
	skip := make(map[string]struct{}, len(drop))
	for _, k := range drop {
		skip[k] = struct{}{}
	}
	out := make([]string, 0, len(env))
	for _, e := range env {
		key, _, ok := strings.Cut(e, "=")
		if ok {
			if _, found := skip[key]; found {
				continue
			}
		}
		out = append(out, e)
	}
	return out
}

// FindRepoRoot locates the zerollama checkout containing markerRel (relative to repo root).
func FindRepoRoot(markerRel string, homeSubdirs ...string) string {
	hasMarker := func(dir string) bool {
		_, err := os.Stat(filepath.Join(dir, markerRel))
		return err == nil
	}
	for _, key := range []string{"ZEROLLAMA_REPO", "OLLAMA_TRAINING_PYTHONPATH"} {
		root := strings.TrimSpace(envconfig.Var(key))
		if root != "" && hasMarker(root) {
			return root
		}
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		if hasMarker(dir) {
			return dir
		}
		for _, rel := range []string{"..", "../..", "../../..", "../../../.."} {
			cand := filepath.Clean(filepath.Join(dir, rel))
			if hasMarker(cand) {
				return cand
			}
		}
	}
	if wd, err := os.Getwd(); err == nil {
		for dir := wd; ; dir = filepath.Dir(dir) {
			if hasMarker(dir) {
				return dir
			}
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
		}
	}
	if len(homeSubdirs) > 0 {
		if home, err := os.UserHomeDir(); err == nil {
			for _, name := range homeSubdirs {
				cand := filepath.Join(home, name)
				if hasMarker(cand) {
					return cand
				}
			}
		}
	}
	return ""
}

// LookRuntimePython prefers runtime/.venv/bin/python3 under the repo root,
// falling back to python3/python on PATH.
func LookRuntimePython(markerRel string, homeSubdirs ...string) (string, error) {
	if root := FindRepoRoot(markerRel, homeSubdirs...); root != "" {
		for _, rel := range []string{
			filepath.Join("runtime", ".venv", "bin", "python3"),
			filepath.Join("runtime", ".venv", "bin", "python"),
		} {
			p := filepath.Join(root, rel)
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				return p, nil
			}
		}
	}
	for _, name := range []string{"python3", "python"} {
		if p, err := exec.LookPath(name); err == nil {
			return p, nil
		}
	}
	return "", fmt.Errorf("python3 not found on PATH")
}

// RuntimePythonPath returns <repo>/runtime when markerRel exists under <repo>.
func RuntimePythonPath(markerRel string, homeSubdirs ...string) string {
	if root := FindRepoRoot(markerRel, homeSubdirs...); root != "" {
		p := filepath.Join(root, "runtime")
		if st, err := os.Stat(p); err == nil && st.IsDir() {
			return p
		}
	}
	return ""
}
