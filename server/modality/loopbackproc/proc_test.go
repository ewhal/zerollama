package loopbackproc

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"os/exec"
	"strings"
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
