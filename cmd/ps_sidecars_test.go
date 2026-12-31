package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestFormatSidecarTableEmpty(t *testing.T) {
	var buf bytes.Buffer
	formatSidecarTable(&buf, nil)
	if buf.Len() != 0 {
		t.Fatalf("expected empty output for nil sidecars, got %q", buf.String())
	}
	formatSidecarTable(&buf, []api.ModalitySidecarStatus{})
	if buf.Len() != 0 {
		t.Fatalf("expected empty output for empty sidecars, got %q", buf.String())
	}
}

func TestFormatSidecarTableColumnsAndValues(t *testing.T) {
	sidecars := []api.ModalitySidecarStatus{
		{
			Name:        "kokoro",
			State:       "ready",
			PID:         4210,
			BaseURL:     "http://127.0.0.1:41234",
			IdleSeconds: 12.4,
		},
		{
			Name:        "neural-vad",
			State:       "stopped",
			PID:         0,
			BaseURL:     "",
			IdleSeconds: 0,
		},
		{
			Name:        "whisper-server",
			State:       "ready",
			PID:         9912,
			BaseURL:     "http://127.0.0.1:45678",
			IdleSeconds: 135,
		},
	}

	var buf bytes.Buffer
	formatSidecarTable(&buf, sidecars)
	got := buf.String()

	lines := strings.Split(strings.TrimRight(got, "\n"), "\n")
	if len(lines) != 4 {
		t.Fatalf("lines = %d, want 4:\n%s", len(lines), got)
	}

	headerFields := strings.Fields(lines[0])
	wantHeader := []string{"SIDECAR", "STATE", "PID", "IDLE", "URL"}
	if strings.Join(headerFields, ",") != strings.Join(wantHeader, ",") {
		t.Fatalf("header = %v, want %v", headerFields, wantHeader)
	}

	row0 := strings.Fields(lines[1])
	if strings.Join(row0, "|") != "kokoro|ready|4210|12s|http://127.0.0.1:41234" {
		t.Fatalf("row0 = %v", row0)
	}
	row1 := strings.Fields(lines[2])
	if strings.Join(row1, "|") != "neural-vad|stopped|-|-|-" {
		t.Fatalf("row1 = %v", row1)
	}
	row2 := strings.Fields(lines[3])
	if strings.Join(row2, "|") != "whisper-server|ready|9912|2m15s|http://127.0.0.1:45678" {
		t.Fatalf("row2 = %v", row2)
	}
}

func TestFormatSidecarIdle(t *testing.T) {
	tests := []struct {
		secs float64
		want string
	}{
		{-5, "-"},
		{0, "-"},
		{0.4, "<1s"},
		{1, "1s"},
		{59.4, "59s"},
		{59.6, "1m"},
		{60, "1m"},
		{125, "2m5s"},
		{3600, "1h"},
		{3665, "1h1m"},
	}
	for _, tc := range tests {
		if got := formatSidecarIdle(tc.secs); got != tc.want {
			t.Errorf("formatSidecarIdle(%v) = %q, want %q", tc.secs, got, tc.want)
		}
	}
}

func newTestAPIClient(t *testing.T, handler http.HandlerFunc) *api.Client {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatalf("parse url: %v", err)
	}
	return api.NewClient(u, srv.Client())
}

func TestPrintModalitySidecarsLive(t *testing.T) {
	client := newTestAPIClient(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/status" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.StatusResponse{
			ModalitySidecars: []api.ModalitySidecarStatus{
				{
					Name:        "kokoro",
					State:       "ready",
					PID:         1234,
					BaseURL:     "http://127.0.0.1:49999",
					IdleSeconds: 0.25,
				},
			},
		})
	})

	var buf bytes.Buffer
	printModalitySidecars(context.Background(), client, &buf)
	got := buf.String()

	if !strings.HasPrefix(got, "\nSIDECAR") {
		t.Fatalf("expected leading blank line + SIDECAR header, got %q", got)
	}
	for _, substr := range []string{"kokoro", "ready", "1234", "<1s", "http://127.0.0.1:49999"} {
		if !strings.Contains(got, substr) {
			t.Errorf("missing %q in output:\n%s", substr, got)
		}
	}
}

func TestPrintModalitySidecarsEmpty(t *testing.T) {
	client := newTestAPIClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.StatusResponse{})
	})

	var buf bytes.Buffer
	printModalitySidecars(context.Background(), client, &buf)
	if buf.Len() != 0 {
		t.Fatalf("expected silent no-op when 0 sidecars, got %q", buf.String())
	}
}

func TestPrintModalitySidecarsQuietOnError(t *testing.T) {
	// Simulates vanilla Ollama returning 404 on /api/status.
	client := newTestAPIClient(t, func(w http.ResponseWriter, r *http.Request) {
		http.NotFound(w, r)
	})

	var buf bytes.Buffer
	printModalitySidecars(context.Background(), client, &buf)
	if buf.Len() != 0 {
		t.Fatalf("expected silent no-op when /api/status returns 404, got %q", buf.String())
	}
}

func TestPrintModalitySidecarsNilClient(t *testing.T) {
	var buf bytes.Buffer
	printModalitySidecars(context.Background(), nil, &buf)
	if buf.Len() != 0 {
		t.Fatalf("expected silent no-op for nil client, got %q", buf.String())
	}
}
