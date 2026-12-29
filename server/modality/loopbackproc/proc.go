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
	"sync/atomic"
	"syscall"
	"time"

	"github.com/ollama/ollama/envconfig"
)

// ErrNotRunning is returned by Wait when no process has been started.
var ErrNotRunning = errors.New("loopback process is not running")

// ErrRetired is returned by Wait after the process has been retired/closed.
var ErrRetired = errors.New("loopback process retired")

// State constants reported by Status.State.
const (
	StateStopped = "stopped"
	StateLoading = "loading"
	StateReady   = "ready"
	StateRetired = "retired"
	StateError   = "error"
)

// Status is a point-in-time snapshot of a supervised Process.
type Status struct {
	Name         string        `json:"name"`
	State        string        `json:"state"`
	PID          int           `json:"pid,omitempty"`
	BaseURL      string        `json:"base_url,omitempty"`
	Generation   int           `json:"generation"`
	StartedAt    time.Time     `json:"started_at,omitempty"`
	LastUsedAt   time.Time     `json:"last_used_at,omitempty"`
	IdleDuration time.Duration `json:"idle_duration,omitempty"`
	EverReady    bool          `json:"ever_ready"`
	LastError    string        `json:"last_error,omitempty"`
}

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
	// IdleTTL, when > 0, enables automatic idle eviction: once the child is
	// ready and has gone at least IdleTTL since its last activity (ready or
	// Touch), a generation-scoped reaper invokes OnIdleEvict (if set) and kills
	// the child via Kill() (not Close()) so a subsequent Start can cold-start
	// it again.
	IdleTTL time.Duration
	// IdleCheckInterval is how often the idle reaper checks for idle eviction.
	// Defaults to IdleTTL/4 clamped to [10ms, 5s] (and <= IdleTTL, >= 1ms) when
	// IdleTTL > 0.
	IdleCheckInterval time.Duration
	// OnIdleEvict is an optional callback invoked with the Process Status
	// snapshot right before the idle reaper kills an idle child.
	OnIdleEvict func(Status)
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

	mu            sync.Mutex
	cmd           *exec.Cmd
	baseURL       string
	ready         chan struct{}
	done          chan struct{}
	genStop       chan struct{}
	startErr      error
	waitErr       error
	retired       bool
	killed        bool
	everReady     bool
	gen           int
	startedAt     time.Time
	lastUsedAt    time.Time
	errBuf        *LimitWriter
	activeReapers atomic.Int32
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
	if cfg.IdleTTL > 0 && cfg.IdleCheckInterval <= 0 {
		interval := cfg.IdleTTL / 4
		if interval < 10*time.Millisecond {
			interval = 10 * time.Millisecond
		}
		if interval > cfg.IdleTTL {
			interval = cfg.IdleTTL
		}
		if interval < time.Millisecond {
			interval = time.Millisecond
		}
		if interval > 5*time.Second {
			interval = 5 * time.Second
		}
		cfg.IdleCheckInterval = interval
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
	errBuf := NewLimitWriter(p.cfg.MaxStderrBytes)
	if cmd.Stderr == nil {
		cmd.Stderr = errBuf
	}
	if cmd.Stdout == nil {
		cmd.Stdout = io.Discard
	}
	if cmd.WaitDelay == 0 {
		cmd.WaitDelay = p.cfg.Grace
	}
	if err := cmd.Start(); err != nil {
		return err
	}

	now := time.Now()
	ready := make(chan struct{})
	done := make(chan struct{})
	genStop := make(chan struct{})
	p.mu.Lock()
	p.stopGenLocked()
	p.gen++
	gen := p.gen
	p.cmd = cmd
	p.baseURL = fmt.Sprintf("http://127.0.0.1:%d", port)
	p.ready = ready
	p.done = done
	p.genStop = genStop
	p.startErr = nil
	p.waitErr = nil
	p.killed = false
	p.startedAt = now
	p.lastUsedAt = now
	p.errBuf = errBuf
	p.mu.Unlock()

	pollCtx := ctx
	if p.cfg.DetachStartCtx || pollCtx == nil {
		pollCtx = context.Background()
	}
	go p.waitReady(pollCtx, ready, done, genStop, gen)
	go p.watchExit(cmd, ready, done, errBuf, gen)
	return nil
}

func (p *Process) stopGenLocked() {
	if p.genStop != nil {
		close(p.genStop)
		p.genStop = nil
	}
}

func (p *Process) watchExit(cmd *exec.Cmd, ready, done chan struct{}, errBuf *LimitWriter, gen int) {
	err := cmd.Wait()
	p.mu.Lock()
	if p.gen == gen {
		p.waitErr = err
		if p.cmd == cmd {
			p.cmd = nil
		}
		p.stopGenLocked()
		select {
		case <-ready:
			if p.startErr == nil && !p.retired && !p.killed {
				p.startErr = fmt.Errorf("%s exited: %v", p.cfg.Name, err)
			}
		default:
			if p.startErr == nil && !p.retired && !p.killed {
				if err != nil {
					p.startErr = fmt.Errorf("%s exited before ready: %w: %s", p.cfg.Name, err, errBuf.String())
				} else {
					p.startErr = fmt.Errorf("%s exited before ready: %s", p.cfg.Name, errBuf.String())
				}
			}
			close(ready)
		}
	}
	p.mu.Unlock()
	close(done)
}

func (p *Process) waitReady(ctx context.Context, ready, done, genStop chan struct{}, gen int) {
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
		if p.gen != gen || p.retired || p.killed || p.cmd == nil {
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
				if p.gen == gen && !p.retired && !p.killed && p.cmd != nil {
					p.everReady = true
					now := time.Now()
					if now.After(p.lastUsedAt) {
						p.lastUsedAt = now
					}
					select {
					case <-ready:
					default:
						close(ready)
					}
					if p.cfg.IdleTTL > 0 && p.genStop == genStop {
						p.activeReapers.Add(1)
						go p.idleReaper(gen, genStop, done)
					}
				}
				p.mu.Unlock()
				return
			}
		}
		timer := time.NewTimer(p.cfg.PollInterval)
		if p.cfg.DetachStartCtx {
			select {
			case <-genStop:
				timer.Stop()
				return
			case <-done:
				timer.Stop()
				return
			case <-timer.C:
			}
			continue
		}
		select {
		case <-genStop:
			timer.Stop()
			return
		case <-done:
			timer.Stop()
			return
		case <-ctx.Done():
			timer.Stop()
			p.failStart(ready, gen, ctx.Err())
			return
		case <-timer.C:
		}
	}
}

func (p *Process) idleReaper(gen int, stop <-chan struct{}, done <-chan struct{}) {
	defer p.activeReapers.Add(-1)
	ticker := time.NewTicker(p.cfg.IdleCheckInterval)
	defer ticker.Stop()
	for {
		select {
		case <-stop:
			return
		case <-done:
			return
		case <-ticker.C:
			var (
				evict   bool
				status  Status
				onEvict func(Status)
			)
			p.mu.Lock()
			if p.gen != gen || p.retired || p.killed || p.cmd == nil {
				p.mu.Unlock()
				return
			}
			now := time.Now()
			if !p.lastUsedAt.IsZero() && now.Sub(p.lastUsedAt) >= p.cfg.IdleTTL {
				status = p.statusLocked(now)
				if status.State == StateReady {
					evict = true
					onEvict = p.cfg.OnIdleEvict
					p.stopGenLocked()
				}
			}
			p.mu.Unlock()

			if evict {
				if onEvict != nil {
					onEvict(status)
				}
				p.killGen(gen)
				return
			}
		}
	}
}

func (p *Process) failStart(ready chan struct{}, gen int, err error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.gen != gen || p.killed || p.retired {
		return
	}
	p.stopGenLocked()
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
		if p.startErr != nil {
			return p.startErr
		}
		if p.killed || p.cmd == nil {
			return ErrNotRunning
		}
		return nil
	}
}

// Touch records recent activity on the process, extending any idle TTL timer.
func (p *Process) Touch() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.lastUsedAt = time.Now()
	p.mu.Unlock()
}

// Status returns a structured point-in-time snapshot of the process lifecycle.
func (p *Process) Status() Status {
	if p == nil {
		return Status{State: StateRetired}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.statusLocked(time.Now())
}

func (p *Process) statusLocked(now time.Time) Status {
	st := Status{
		Name:       p.cfg.Name,
		Generation: p.gen,
		StartedAt:  p.startedAt,
		LastUsedAt: p.lastUsedAt,
		EverReady:  p.everReady,
	}
	if p.cmd != nil {
		st.BaseURL = p.baseURL
		if p.cmd.Process != nil {
			st.PID = p.cmd.Process.Pid
		}
	}
	if p.startErr != nil {
		st.LastError = p.startErr.Error()
	}

	switch {
	case p.retired:
		st.State = StateRetired
	case p.cmd != nil:
		readyClosed := false
		if p.ready != nil {
			select {
			case <-p.ready:
				readyClosed = true
			default:
			}
		}
		if readyClosed {
			if p.startErr != nil {
				st.State = StateError
			} else {
				st.State = StateReady
				if !p.lastUsedAt.IsZero() {
					if d := now.Sub(p.lastUsedAt); d > 0 {
						st.IdleDuration = d
					}
				}
			}
		} else {
			st.State = StateLoading
		}
	case p.startErr != nil:
		st.State = StateError
	default:
		st.State = StateStopped
	}
	return st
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
	p.stopGenLocked()
	if p.startErr == nil {
		p.startErr = err
	}
	cmd := p.cmd
	p.cmd = nil
	p.mu.Unlock()
	SignalTerm(cmd)
}

func (p *Process) beginKillLocked() (*exec.Cmd, chan struct{}) {
	p.stopGenLocked()
	cmd := p.cmd
	done := p.done
	ready := p.ready
	if cmd != nil {
		p.killed = true
		p.cmd = nil
		p.ready = nil
		if ready != nil {
			select {
			case <-ready:
			default:
				close(ready)
			}
		}
	}
	return cmd, done
}

func (p *Process) finishKill(cmd *exec.Cmd, done chan struct{}) {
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

func (p *Process) killGen(gen int) {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.gen != gen {
		p.mu.Unlock()
		return
	}
	cmd, done := p.beginKillLocked()
	p.mu.Unlock()
	p.finishKill(cmd, done)
}

// Kill stops the current child (SIGTERM then SIGKILL after Grace) without retiring.
func (p *Process) Kill() {
	if p == nil {
		return
	}
	p.mu.Lock()
	cmd, done := p.beginKillLocked()
	p.mu.Unlock()
	p.finishKill(cmd, done)
}

// Close marks the process retired, unblocks any Wait callers, and kills the child.
func (p *Process) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.retired = true
	p.stopGenLocked()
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
	if p == nil {
		return ""
	}
	p.mu.Lock()
	buf := p.errBuf
	p.mu.Unlock()
	if buf == nil {
		return ""
	}
	return buf.String()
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
