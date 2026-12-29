package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

// TestStatusSidecarHelperProcess acts as a lightweight loopback HTTP /health
// child process when invoked with GO_WANT_SIDECAR_HELPER_PROCESS=1.
func TestStatusSidecarHelperProcess(t *testing.T) {
	if os.Getenv("GO_WANT_SIDECAR_HELPER_PROCESS") != "1" {
		return
	}
	portStr := os.Getenv("SIDECAR_HELPER_PORT")
	if os.Getenv("SIDECAR_HELPER_FAIL") == "1" {
		fmt.Fprintln(os.Stderr, "simulated sidecar boot failure")
		os.Exit(2)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	srv := &http.Server{
		Addr:    "127.0.0.1:" + portStr,
		Handler: mux,
	}
	_ = srv.ListenAndServe()
	os.Exit(0)
}

func startStatusSidecarHelper(fail bool) func(port int) (*exec.Cmd, error) {
	return func(port int) (*exec.Cmd, error) {
		cmd := exec.Command(os.Args[0], "-test.run=^TestStatusSidecarHelperProcess$")
		env := append(os.Environ(),
			"GO_WANT_SIDECAR_HELPER_PROCESS=1",
			"SIDECAR_HELPER_PORT="+strconv.Itoa(port),
		)
		if fail {
			env = append(env, "SIDECAR_HELPER_FAIL=1")
		}
		cmd.Env = env
		return cmd, nil
	}
}

func TestModalitySidecarStatusesEmptyAndNilRegistry(t *testing.T) {
	if got := modalitySidecarStatusesFromRegistry(nil); got != nil {
		t.Fatalf("nil registry returned %+v, want nil", got)
	}
	reg := loopbackproc.NewRegistry()
	if got := modalitySidecarStatusesFromRegistry(reg); got != nil {
		t.Fatalf("empty registry returned %+v, want nil", got)
	}
}

func TestModalitySidecarStatusesFromRegistrySnapshots(t *testing.T) {
	reg := loopbackproc.NewRegistry()

	stopped := loopbackproc.New(loopbackproc.Config{Name: "neural-vad"})
	reg.Register(stopped)

	ready := loopbackproc.New(loopbackproc.Config{
		Name:          "kokoro",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	defer ready.Close()
	if err := ready.Start(context.Background(), startStatusSidecarHelper(false)); err != nil {
		t.Fatalf("ready Start: %v", err)
	}
	if err := ready.Wait(context.Background()); err != nil {
		t.Fatalf("ready Wait: %v", err)
	}
	reg.Register(ready)

	failed := loopbackproc.New(loopbackproc.Config{
		Name:          "whisper-server",
		HealthTimeout: 2 * time.Second,
		PollInterval:  10 * time.Millisecond,
	})
	defer failed.Close()
	if err := failed.Start(context.Background(), startStatusSidecarHelper(true)); err != nil {
		t.Fatalf("failed Start: %v", err)
	}
	if err := failed.Wait(context.Background()); err == nil {
		t.Fatal("expected failed Wait error")
	}
	reg.Register(failed)

	time.Sleep(15 * time.Millisecond)

	got := modalitySidecarStatusesFromRegistry(reg)
	if len(got) != 3 {
		t.Fatalf("len(got) = %d, want 3 (%+v)", len(got), got)
	}
	// Deterministic sort order by Name: kokoro, neural-vad, whisper-server.
	if got[0].Name != "kokoro" || got[1].Name != "neural-vad" || got[2].Name != "whisper-server" {
		t.Fatalf("unexpected order: %q, %q, %q", got[0].Name, got[1].Name, got[2].Name)
	}

	// Ready sidecar populates live fields.
	k := got[0]
	if k.State != loopbackproc.StateReady {
		t.Fatalf("kokoro state = %q, want %q", k.State, loopbackproc.StateReady)
	}
	if k.PID <= 0 {
		t.Fatalf("kokoro pid = %d, want > 0", k.PID)
	}
	if !strings.HasPrefix(k.BaseURL, "http://127.0.0.1:") {
		t.Fatalf("kokoro base_url = %q", k.BaseURL)
	}
	if k.Generation != 1 {
		t.Fatalf("kokoro generation = %d, want 1", k.Generation)
	}
	if k.StartedAt.IsZero() || k.LastUsedAt.IsZero() {
		t.Fatalf("kokoro timestamps zero: started=%v last_used=%v", k.StartedAt, k.LastUsedAt)
	}
	if k.IdleSeconds <= 0 {
		t.Fatalf("kokoro idle_seconds = %v, want > 0", k.IdleSeconds)
	}
	if !k.EverReady {
		t.Fatal("kokoro ever_ready = false, want true")
	}
	if k.LastError != "" {
		t.Fatalf("kokoro last_error = %q, want empty", k.LastError)
	}

	// Stopped sidecar omits optional/zero JSON fields cleanly.
	nv := got[1]
	if nv.State != loopbackproc.StateStopped || nv.PID != 0 || nv.BaseURL != "" || nv.IdleSeconds != 0 || nv.EverReady {
		t.Fatalf("unexpected stopped snapshot: %+v", nv)
	}
	rawStopped, err := json.Marshal(nv)
	if err != nil {
		t.Fatalf("marshal stopped: %v", err)
	}
	var stoppedMap map[string]any
	if err := json.Unmarshal(rawStopped, &stoppedMap); err != nil {
		t.Fatalf("unmarshal stopped: %v", err)
	}
	for _, omitted := range []string{"pid", "base_url", "started_at", "last_used_at", "idle_seconds", "last_error"} {
		if _, exists := stoppedMap[omitted]; exists {
			t.Fatalf("expected stopped field %q omitted from JSON, got %s", omitted, string(rawStopped))
		}
	}

	// Failed sidecar reports error state and last_error.
	ws := got[2]
	if ws.State != loopbackproc.StateError {
		t.Fatalf("whisper state = %q, want %q", ws.State, loopbackproc.StateError)
	}
	if !strings.Contains(ws.LastError, "simulated sidecar boot failure") {
		t.Fatalf("whisper last_error = %q, want stderr failure message", ws.LastError)
	}
	if ws.EverReady {
		t.Fatal("whisper ever_ready = true, want false")
	}
}

func TestStatusHandlerModalitySidecarsOmitEmpty(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "1")

	if snaps := loopbackproc.DefaultRegistry.Snapshots(); len(snaps) != 0 {
		t.Fatalf("expected clean DefaultRegistry before test, got %+v", snaps)
	}

	s := Server{}
	w := createRequest(t, s.StatusHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}

	var raw map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &raw); err != nil {
		t.Fatalf("unmarshal raw status: %v", err)
	}
	if _, exists := raw["modality_sidecars"]; exists {
		t.Fatalf("expected modality_sidecars omitted when empty, got %v", raw["modality_sidecars"])
	}
}

func TestStatusHandlerIncludesLiveModalitySidecars(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "1")

	pWhisper := loopbackproc.New(loopbackproc.Config{
		Name:          "whisper-server",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	pKokoro := loopbackproc.New(loopbackproc.Config{
		Name:          "kokoro",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	t.Cleanup(func() {
		loopbackproc.DefaultRegistry.Unregister(pWhisper)
		loopbackproc.DefaultRegistry.Unregister(pKokoro)
		pWhisper.Close()
		pKokoro.Close()
	})

	for _, p := range []*loopbackproc.Process{pWhisper, pKokoro} {
		if err := p.Start(context.Background(), startStatusSidecarHelper(false)); err != nil {
			t.Fatalf("Start: %v", err)
		}
		if err := p.Wait(context.Background()); err != nil {
			t.Fatalf("Wait: %v", err)
		}
		loopbackproc.DefaultRegistry.Register(p)
	}

	time.Sleep(15 * time.Millisecond)

	s := Server{}
	w := createRequest(t, s.StatusHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}

	var resp api.StatusResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal StatusResponse: %v", err)
	}
	if len(resp.ModalitySidecars) != 2 {
		t.Fatalf("len(ModalitySidecars) = %d, want 2 (%+v)", len(resp.ModalitySidecars), resp.ModalitySidecars)
	}
	if resp.ModalitySidecars[0].Name != "kokoro" || resp.ModalitySidecars[1].Name != "whisper-server" {
		t.Fatalf("unexpected sidecar order: %+v", resp.ModalitySidecars)
	}
	for _, sc := range resp.ModalitySidecars {
		if sc.State != loopbackproc.StateReady {
			t.Fatalf("%s state = %q, want ready", sc.Name, sc.State)
		}
		if sc.PID <= 0 {
			t.Fatalf("%s pid = %d, want > 0", sc.Name, sc.PID)
		}
		if !strings.HasPrefix(sc.BaseURL, "http://127.0.0.1:") {
			t.Fatalf("%s base_url = %q", sc.Name, sc.BaseURL)
		}
		if sc.Generation != 1 || !sc.EverReady {
			t.Fatalf("%s gen=%d ever_ready=%v", sc.Name, sc.Generation, sc.EverReady)
		}
		if sc.StartedAt.IsZero() || sc.LastUsedAt.IsZero() || sc.IdleSeconds <= 0 {
			t.Fatalf("%s timing invalid: started=%v last_used=%v idle=%v", sc.Name, sc.StartedAt, sc.LastUsedAt, sc.IdleSeconds)
		}
	}
}
