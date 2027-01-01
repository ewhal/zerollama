package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestFormatSleepSteerTableEmpty(t *testing.T) {
	var buf bytes.Buffer
	formatSleepSteerTable(&buf, nil)
	if buf.Len() != 0 {
		t.Fatalf("expected empty output for nil profiles, got %q", buf.String())
	}
	formatSleepSteerTable(&buf, []api.SleepSteerProfileStatus{})
	if buf.Len() != 0 {
		t.Fatalf("expected empty output for empty profiles, got %q", buf.String())
	}
}

func TestFormatSleepSteerTableColumnsAndValues(t *testing.T) {
	profiles := []api.SleepSteerProfileStatus{
		{
			Namespace:     "default",
			ActiveCycleID: "cyc_1001_ab",
			ModelName:     "qwen3:8b",
			NeuronCount:   3,
			RollbackDepth: 2,
			ActivatedAt:   time.Now().Add(-5 * time.Minute),
		},
		{
			Namespace:     "coding",
			ActiveCycleID: "cyc_2002_cd",
			ModelName:     "gemma3:4b",
			NeuronCount:   1,
			RollbackDepth: 0,
		},
	}

	var buf bytes.Buffer
	formatSleepSteerTable(&buf, profiles)
	got := buf.String()

	lines := strings.Split(strings.TrimRight(got, "\n"), "\n")
	if len(lines) != 4 {
		t.Fatalf("lines = %d, want 4:\n%s", len(lines), got)
	}
	if strings.TrimSpace(lines[0]) != "ACTIVE SLEEP STEERING" {
		t.Fatalf("title = %q, want ACTIVE SLEEP STEERING", lines[0])
	}
	headerFields := strings.Fields(lines[1])
	wantHeader := []string{"NAMESPACE", "MODEL", "CYCLE", "PUSHES", "ROLLBACK", "ACTIVATED"}
	if strings.Join(headerFields, ",") != strings.Join(wantHeader, ",") {
		t.Fatalf("header = %v, want %v", headerFields, wantHeader)
	}

	row0 := strings.Fields(lines[2])
	if len(row0) < 6 || row0[0] != "default" || row0[1] != "qwen3:8b" || row0[2] != "cyc_1001_ab" || row0[3] != "3" || row0[4] != "2" {
		t.Fatalf("row0 = %v", row0)
	}
	if !strings.Contains(lines[2], "ago") {
		t.Fatalf("expected human relative activated time in row0, got %q", lines[2])
	}

	row1 := strings.Fields(lines[3])
	if strings.Join(row1, "|") != "coding|gemma3:4b|cyc_2002_cd|1|0|-" {
		t.Fatalf("row1 = %v", row1)
	}
}

func TestPrintPsSleepSteerLiveAndAfterSidecars(t *testing.T) {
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
					PID:         4321,
					BaseURL:     "http://127.0.0.1:41111",
					IdleSeconds: 4,
				},
			},
			SleepSteer: []api.SleepSteerProfileStatus{
				{
					Namespace:     "default",
					ActiveCycleID: "cyc_live_1",
					ModelName:     "qwen3:8b",
					NeuronCount:   2,
					RollbackDepth: 1,
					ActivatedAt:   time.Now().Add(-2 * time.Minute),
				},
			},
		})
	})

	var buf bytes.Buffer
	printModalitySidecars(context.Background(), client, &buf)
	got := buf.String()

	sidecarIdx := strings.Index(got, "SIDECAR")
	steerIdx := strings.Index(got, "ACTIVE SLEEP STEERING")
	if sidecarIdx < 0 || steerIdx < 0 || sidecarIdx >= steerIdx {
		t.Fatalf("expected ACTIVE SLEEP STEERING after SIDECAR table, got:\n%s", got)
	}
	for _, substr := range []string{"NAMESPACE", "MODEL", "CYCLE", "PUSHES", "ROLLBACK", "ACTIVATED", "default", "qwen3:8b", "cyc_live_1"} {
		if !strings.Contains(got, substr) {
			t.Errorf("missing %q in output:\n%s", substr, got)
		}
	}
}

func TestPrintPsSleepSteerOnlyNoSidecars(t *testing.T) {
	client := newTestAPIClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.StatusResponse{
			SleepSteer: []api.SleepSteerProfileStatus{
				{
					Namespace:     "research",
					ActiveCycleID: "cyc_solo_1",
					ModelName:     "llama3.2:3b",
					NeuronCount:   4,
					RollbackDepth: 0,
				},
			},
		})
	})

	var buf bytes.Buffer
	printModalitySidecars(context.Background(), client, &buf)
	got := buf.String()

	if strings.Contains(got, "SIDECAR") {
		t.Fatalf("did not expect SIDECAR table when no sidecars registered:\n%s", got)
	}
	if !strings.Contains(got, "ACTIVE SLEEP STEERING") {
		t.Fatalf("expected ACTIVE SLEEP STEERING header, got:\n%s", got)
	}
	for _, substr := range []string{"research", "llama3.2:3b", "cyc_solo_1"} {
		if !strings.Contains(got, substr) {
			t.Errorf("missing %q in output:\n%s", substr, got)
		}
	}
}

func TestNewCLIExposesNeuronsSubcommands(t *testing.T) {
	root := NewCLI()
	neuronsCmd, _, err := root.Find([]string{"neurons"})
	if err != nil || neuronsCmd == nil || neuronsCmd.Name() != "neurons" {
		t.Fatalf("expected root CLI to expose 'neurons' command (cmd=%v, err=%v)", neuronsCmd, err)
	}
	for _, sub := range []string{"index", "map", "calibrate-residual"} {
		found, _, err := root.Find([]string{"neurons", sub})
		if err != nil || found == nil || found.Name() != sub {
			t.Errorf("expected 'zerollama neurons %s' subcommand (found=%v, err=%v)", sub, found, err)
		}
	}
}
