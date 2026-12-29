package loopbackproc

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestLimitWriterDrainsPastCap(t *testing.T) {
	w := NewLimitWriter(8)
	n, err := io.Copy(w, bytes.NewReader([]byte("0123456789abcdef")))
	if err != nil {
		t.Fatalf("Copy error: %v", err)
	}
	if n != 16 {
		t.Fatalf("copied %d bytes, want 16 (short write would stall child stderr pipe)", n)
	}
	if got := w.String(); got != "01234567" {
		t.Fatalf("String() = %q, want %q", got, "01234567")
	}
	w.Reset()
	if got := w.String(); got != "" {
		t.Fatalf("after Reset, String() = %q", got)
	}
}

func TestFilterEnv(t *testing.T) {
	got := FilterEnv([]string{"A=1", "PYTHONPATH=/old", "CUDA_VISIBLE_DEVICES=0", "B=2"}, "PYTHONPATH", "CUDA_VISIBLE_DEVICES")
	want := []string{"A=1", "B=2"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestProcessExitBeforeReadyReportsStderr(t *testing.T) {
	p := New(Config{
		Name:          "test-proc",
		HealthTimeout: 2 * time.Second,
		PollInterval:  10 * time.Millisecond,
	})
	err := p.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		return exec.Command("sh", "-c", "echo boom >&2; exit 2"), nil
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer p.Close()

	err = p.Wait(context.Background())
	if err == nil {
		t.Fatal("expected error from exiting child")
	}
	if !strings.Contains(err.Error(), "exited before ready") || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("unexpected Wait error: %v", err)
	}
	if p.Ready() {
		t.Fatal("Ready() should be false after exit")
	}
}

func TestProcessHealthReadyAndClose(t *testing.T) {
	p := New(Config{
		Name:          "test-http",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	// Use python3 stdlib http.server or tiny inline python HTTP /health responder.
	script := `import http.server, json, sys
port = int(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"status": "ok"}).encode())
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
`
	err := p.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		return exec.Command("python3", "-c", script, strings.TrimPrefix(http.StatusText(0), "")+itoa(port)), nil
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if !p.Ready() || !p.EverReady() {
		t.Fatalf("expected Ready && EverReady")
	}
	base, alive, retired := p.Snapshot()
	if !alive || retired || !strings.HasPrefix(base, "http://127.0.0.1:") {
		t.Fatalf("unexpected snapshot: base=%q alive=%v retired=%v", base, alive, retired)
	}
	p.Close()
	if p.Ready() || !p.Retired() {
		t.Fatalf("expected !Ready && Retired after Close")
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func startPythonHealthServer(delaySec float64) func(port int) (*exec.Cmd, error) {
	script := `import http.server, json, sys, time
port = int(sys.argv[1])
delay = float(sys.argv[2])
if delay > 0:
    time.sleep(delay)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"status": "ok"}).encode())
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
`
	return func(port int) (*exec.Cmd, error) {
		return exec.Command("python3", "-c", script, strconv.Itoa(port), strconv.FormatFloat(delaySec, 'f', 3, 64)), nil
	}
}

func waitForCondition(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", desc)
}

func TestStatusTransitions(t *testing.T) {
	p := New(Config{
		Name:          "status-test",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  15 * time.Millisecond,
	})
	defer p.Close()

	// Initial state: stopped.
	st := p.Status()
	if st.Name != "status-test" || st.State != StateStopped || st.PID != 0 || st.BaseURL != "" || st.Generation != 0 || !st.StartedAt.IsZero() || !st.LastUsedAt.IsZero() || st.IdleDuration != 0 || st.EverReady || st.LastError != "" {
		t.Fatalf("unexpected initial status: %+v", st)
	}

	// Start with a short delay so we deterministically observe "loading".
	if err := p.Start(context.Background(), startPythonHealthServer(0.25)); err != nil {
		t.Fatalf("Start: %v", err)
	}
	st = p.Status()
	if st.State != StateLoading {
		t.Fatalf("State during startup = %q, want %q (status=%+v)", st.State, StateLoading, st)
	}
	if st.PID <= 0 || !strings.HasPrefix(st.BaseURL, "http://127.0.0.1:") || st.Generation != 1 || st.StartedAt.IsZero() || st.EverReady || st.LastError != "" {
		t.Fatalf("unexpected loading status: %+v", st)
	}

	// Wait for ready.
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	st = p.Status()
	if st.State != StateReady {
		t.Fatalf("State after Wait = %q, want %q", st.State, StateReady)
	}
	if st.PID <= 0 || !strings.HasPrefix(st.BaseURL, "http://127.0.0.1:") || st.Generation != 1 || !st.EverReady || st.LastError != "" || st.LastUsedAt.IsZero() {
		t.Fatalf("unexpected ready status: %+v", st)
	}
	gen1PID := st.PID

	// Kill transitions ready -> stopped without retiring or recording an error.
	p.Kill()
	st = p.Status()
	if st.State != StateStopped {
		t.Fatalf("State after Kill = %q, want %q (status=%+v)", st.State, StateStopped, st)
	}
	if st.PID != 0 || st.BaseURL != "" || st.Generation != 1 || !st.EverReady || st.IdleDuration != 0 || st.LastError != "" {
		t.Fatalf("unexpected stopped-after-Kill status: %+v", st)
	}
	if err := p.Wait(context.Background()); !errors.Is(err, ErrNotRunning) {
		t.Fatalf("Wait after Kill = %v, want ErrNotRunning", err)
	}

	// Restart transitions stopped -> ready with incremented generation and new PID.
	if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start gen2: %v", err)
	}
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait gen2: %v", err)
	}
	st = p.Status()
	if st.State != StateReady || st.Generation != 2 || st.PID <= 0 || st.PID == gen1PID {
		t.Fatalf("unexpected gen2 ready status: %+v (gen1PID=%d)", st, gen1PID)
	}

	// Close transitions ready -> retired.
	p.Close()
	st = p.Status()
	if st.State != StateRetired {
		t.Fatalf("State after Close = %q, want %q (status=%+v)", st.State, StateRetired, st)
	}
	if st.PID != 0 || st.BaseURL != "" || st.IdleDuration != 0 || st.LastError != "" {
		t.Fatalf("unexpected retired status: %+v", st)
	}
}

func TestStatusErrorTransitions(t *testing.T) {
	// Nil process safety.
	var nilProc *Process
	if st := nilProc.Status(); st.State != StateRetired {
		t.Fatalf("nil Process Status().State = %q, want %q", st.State, StateRetired)
	}
	nilProc.Touch() // must not panic

	// 1. Exit before ready -> error.
	p1 := New(Config{
		Name:          "err-before-ready",
		HealthTimeout: 2 * time.Second,
		PollInterval:  10 * time.Millisecond,
	})
	defer p1.Close()
	if err := p1.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		return exec.Command("sh", "-c", "echo crash >&2; exit 3"), nil
	}); err != nil {
		t.Fatalf("Start p1: %v", err)
	}
	_ = p1.Wait(context.Background())
	st := p1.Status()
	if st.State != StateError || st.PID != 0 || !strings.Contains(st.LastError, "exited before ready") || !strings.Contains(st.LastError, "crash") {
		t.Fatalf("unexpected error-before-ready status: %+v", st)
	}

	// 2. Unexpected crash after ready -> error.
	p2 := New(Config{
		Name:              "err-after-ready",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           5 * time.Second,
		IdleCheckInterval: 50 * time.Millisecond,
	})
	defer p2.Close()
	if err := p2.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start p2: %v", err)
	}
	if err := p2.Wait(context.Background()); err != nil {
		t.Fatalf("Wait p2: %v", err)
	}
	cmd, done := p2.Cmd()
	if cmd == nil || cmd.Process == nil {
		t.Fatal("expected live child cmd")
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("Process.Kill: %v", err)
	}
	<-done
	st = p2.Status()
	if st.State != StateError || st.PID != 0 || !st.EverReady || !strings.Contains(st.LastError, "exited") {
		t.Fatalf("unexpected crash-after-ready status: %+v", st)
	}
	waitForCondition(t, time.Second, "reaper exit after crash", func() bool {
		return p2.activeReapers.Load() == 0
	})

	// 3. MarkDown -> error.
	p3 := New(Config{
		Name:              "err-markdown",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           5 * time.Second,
		IdleCheckInterval: 50 * time.Millisecond,
	})
	defer p3.Close()
	if err := p3.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start p3: %v", err)
	}
	if err := p3.Wait(context.Background()); err != nil {
		t.Fatalf("Wait p3: %v", err)
	}
	p3.MarkDown(errors.New("connection reset"))
	st = p3.Status()
	if st.State != StateError || st.PID != 0 || st.LastError != "connection reset" {
		t.Fatalf("unexpected MarkDown status: %+v", st)
	}
	waitForCondition(t, time.Second, "reaper exit after MarkDown", func() bool {
		return p3.activeReapers.Load() == 0
	})
}

func TestTouchExtendsIdleTimer(t *testing.T) {
	const idleTTL = 180 * time.Millisecond
	var evictions atomic.Int32
	evictedCh := make(chan Status, 1)

	p := New(Config{
		Name:              "touch-test",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           idleTTL,
		IdleCheckInterval: 20 * time.Millisecond,
		OnIdleEvict: func(st Status) {
			evictions.Add(1)
			select {
			case evictedCh <- st:
			default:
			}
		},
	})
	defer p.Close()

	if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait: %v", err)
	}

	// Touch repeatedly for ~360ms (2x IdleTTL) — must stay alive and ready.
	for range 8 {
		time.Sleep(45 * time.Millisecond)
		p.Touch()
		st := p.Status()
		if st.State != StateReady {
			t.Fatalf("evicted early despite Touch(): status=%+v", st)
		}
		if st.IdleDuration >= idleTTL {
			t.Fatalf("IdleDuration=%v after Touch(), expected < %v", st.IdleDuration, idleTTL)
		}
	}
	if got := evictions.Load(); got != 0 {
		t.Fatalf("evictions = %d during active Touch(), want 0", got)
	}

	// Stop touching and verify eviction fires.
	select {
	case st := <-evictedCh:
		if st.State != StateReady || st.IdleDuration < idleTTL {
			t.Fatalf("unexpected OnIdleEvict status: %+v", st)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for idle eviction after stopping Touch()")
	}

	waitForCondition(t, 2*time.Second, "stopped state after eviction", func() bool {
		return p.Status().State == StateStopped && p.activeReapers.Load() == 0
	})
	if got := evictions.Load(); got != 1 {
		t.Fatalf("evictions = %d, want 1", got)
	}
}

func TestIdleTTLEvictionAndRestart(t *testing.T) {
	const idleTTL = 100 * time.Millisecond
	evictedCh := make(chan Status, 2)

	p := New(Config{
		Name:              "idle-evict-test",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           idleTTL,
		IdleCheckInterval: 20 * time.Millisecond,
		OnIdleEvict: func(st Status) {
			evictedCh <- st
		},
	})
	defer p.Close()

	// Generation 1.
	if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start gen1: %v", err)
	}
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait gen1: %v", err)
	}
	gen1Status := p.Status()
	if gen1Status.State != StateReady || gen1Status.Generation != 1 || gen1Status.PID <= 0 {
		t.Fatalf("unexpected gen1 status: %+v", gen1Status)
	}

	// Let gen1 go idle and be evicted.
	select {
	case st := <-evictedCh:
		if st.Name != "idle-evict-test" || st.State != StateReady || st.PID != gen1Status.PID || st.BaseURL != gen1Status.BaseURL || st.Generation != 1 || st.IdleDuration < idleTTL || !st.EverReady || st.LastError != "" {
			t.Fatalf("unexpected OnIdleEvict status: %+v (gen1=%+v)", st, gen1Status)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for gen1 idle eviction")
	}

	waitForCondition(t, 2*time.Second, "gen1 stopped after idle eviction", func() bool {
		return p.Status().State == StateStopped && p.activeReapers.Load() == 0
	})
	if p.Ready() || p.Retired() {
		t.Fatalf("expected !Ready && !Retired after idle eviction; Ready=%v Retired=%v", p.Ready(), p.Retired())
	}
	if st := p.Status(); st.PID != 0 || st.LastError != "" || !st.EverReady {
		t.Fatalf("unexpected post-eviction status: %+v", st)
	}
	if err := p.Wait(context.Background()); !errors.Is(err, ErrNotRunning) {
		t.Fatalf("Wait after idle eviction = %v, want ErrNotRunning", err)
	}

	// Generation 2: transparent cold restart after eviction.
	if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start gen2: %v", err)
	}
	if err := p.Wait(context.Background()); err != nil {
		t.Fatalf("Wait gen2: %v", err)
	}
	gen2Status := p.Status()
	if gen2Status.State != StateReady || gen2Status.Generation != 2 || gen2Status.PID <= 0 || gen2Status.PID == gen1Status.PID {
		t.Fatalf("unexpected gen2 status: %+v (gen1PID=%d)", gen2Status, gen1Status.PID)
	}

	// Close stops gen2 and its reaper cleanly.
	p.Close()
	if st := p.Status(); st.State != StateRetired {
		t.Fatalf("State after Close = %q, want %q", st.State, StateRetired)
	}
	waitForCondition(t, time.Second, "gen2 reaper exit after Close", func() bool {
		return p.activeReapers.Load() == 0
	})
}

func TestKillAndCloseStopReaperNoRace(t *testing.T) {
	// 1. Multiple Start -> Kill cycles with active idle reaper must never leak reapers.
	p := New(Config{
		Name:              "reaper-lifecycle",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           5 * time.Second,
		IdleCheckInterval: 20 * time.Millisecond,
	})
	for i := 1; i <= 3; i++ {
		if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
			t.Fatalf("cycle %d Start: %v", i, err)
		}
		if err := p.Wait(context.Background()); err != nil {
			t.Fatalf("cycle %d Wait: %v", i, err)
		}
		if got := p.activeReapers.Load(); got != 1 {
			t.Fatalf("cycle %d activeReapers = %d, want 1", i, got)
		}
		p.Kill()
		waitForCondition(t, time.Second, "reaper exit after Kill", func() bool {
			return p.activeReapers.Load() == 0
		})
		if st := p.Status(); st.State != StateStopped || st.Generation != i {
			t.Fatalf("cycle %d status after Kill = %+v", i, st)
		}
	}
	p.Close()

	// 2. Kill during loading unblocks Wait with ErrNotRunning and stops cleanly.
	pLoad := New(Config{
		Name:              "kill-while-loading",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      15 * time.Millisecond,
		DetachStartCtx:    true,
		IdleTTL:           5 * time.Second,
		IdleCheckInterval: 20 * time.Millisecond,
	})
	defer pLoad.Close()
	if err := pLoad.Start(context.Background(), startPythonHealthServer(3.0)); err != nil {
		t.Fatalf("Start pLoad: %v", err)
	}
	waitErrCh := make(chan error, 1)
	go func() {
		waitErrCh <- pLoad.Wait(context.Background())
	}()
	time.Sleep(40 * time.Millisecond)
	pLoad.Kill()
	select {
	case err := <-waitErrCh:
		if !errors.Is(err, ErrNotRunning) {
			t.Fatalf("Wait during Kill = %v, want ErrNotRunning", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Wait blocked after Kill during loading")
	}
	if st := pLoad.Status(); st.State != StateStopped || pLoad.activeReapers.Load() != 0 {
		t.Fatalf("unexpected status after Kill during loading: %+v activeReapers=%d", st, pLoad.activeReapers.Load())
	}

	// 3. Concurrent Touch / Status / Kill / Close while idle eviction races.
	pRace := New(Config{
		Name:              "race-test",
		HealthTimeout:     5 * time.Second,
		HealthClient:      &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:      10 * time.Millisecond,
		IdleTTL:           40 * time.Millisecond,
		IdleCheckInterval: 10 * time.Millisecond,
		OnIdleEvict: func(st Status) {
			// Calling Status inside OnIdleEvict must not deadlock.
			_ = st.State
		},
	})
	if err := pRace.Start(context.Background(), startPythonHealthServer(0)); err != nil {
		t.Fatalf("Start pRace: %v", err)
	}
	if err := pRace.Wait(context.Background()); err != nil {
		t.Fatalf("Wait pRace: %v", err)
	}

	var wg sync.WaitGroup
	stopReaders := make(chan struct{})
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stopReaders:
					return
				default:
					pRace.Touch()
					_ = pRace.Status()
					_ = pRace.Ready()
					time.Sleep(5 * time.Millisecond)
				}
			}
		}()
	}

	time.Sleep(35 * time.Millisecond)
	// Race Close() and Kill() concurrently with active readers and the idle reaper.
	var closeWG sync.WaitGroup
	closeWG.Add(2)
	go func() {
		defer closeWG.Done()
		pRace.Kill()
	}()
	go func() {
		defer closeWG.Done()
		pRace.Close()
	}()
	closeWG.Wait()
	close(stopReaders)
	wg.Wait()

	if st := pRace.Status(); st.State != StateRetired {
		t.Fatalf("pRace final state = %q, want %q", st.State, StateRetired)
	}
	waitForCondition(t, time.Second, "pRace reaper exit", func() bool {
		return pRace.activeReapers.Load() == 0
	})
}
