package agentstats_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/agentstats"
)

func TestInitTruncatesAndRecords(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "gemma-agent.jsonl")

	if err := agentstats.Init(logPath); err != nil {
		t.Fatal(err)
	}
	agentstats.Record("request_in", map[string]any{
		"model":             "gemma4:26b-optiq",
		"prompt_cache_key":  "hermes:main",
		"prompt_tokens":     6587,
	})
	agentstats.Record("ignored", map[string]any{"model": "llama3.2:3b"})

	raw, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("lines=%d want 2 (serve_start + one record)", len(lines))
	}
	var start map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &start); err != nil {
		t.Fatal(err)
	}
	if start["event"] != "serve_start" {
		t.Fatalf("first event=%v", start["event"])
	}
	if start["version"] == "" {
		t.Fatal("serve_start missing version")
	}
	if _, ok := start["pid"]; !ok {
		t.Fatal("serve_start missing pid")
	}

	var row map[string]any
	if err := json.Unmarshal([]byte(lines[1]), &row); err != nil {
		t.Fatal(err)
	}
	if row["event"] != "request_in" {
		t.Fatalf("event=%v", row["event"])
	}

	if err := agentstats.Init(logPath); err != nil {
		t.Fatal(err)
	}
	agentstats.Record("request_in", map[string]any{"model": "gemma4:26b-optiq"})
	raw2, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	lines2 := strings.Split(strings.TrimSpace(string(raw2)), "\n")
	if len(lines2) != 2 {
		t.Fatalf("after re-init lines=%d want 2 (truncated)", len(lines2))
	}
	prevPath := logPath + ".prev"
	if _, err := os.Stat(prevPath); err != nil {
		t.Fatalf("expected rotated previous log at %s: %v", prevPath, err)
	}
	var restart map[string]any
	if err := json.Unmarshal([]byte(lines2[0]), &restart); err != nil {
		t.Fatal(err)
	}
	if restart["previous_log"] != prevPath {
		t.Fatalf("previous_log=%v want %s", restart["previous_log"], prevPath)
	}
}

func TestMaybeRecordRunnerLine(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "gemma-agent.jsonl")
	if err := agentstats.Init(logPath); err != nil {
		t.Fatal(err)
	}
	line := `time=2026-07-03T11:00:00.000-07:00 level=INFO source=cache.go:160 msg="cache hit" total=6603 matched=6583 cached=6583 left=20 utilization_pct=99.7`
	agentstats.MaybeRecordRunnerLine(line)

	raw, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "mlx_cache") {
		t.Fatalf("missing mlx_cache in %q", string(raw))
	}
}

func TestTelemetryCacheHitRatio(t *testing.T) {
	tests := []struct {
		name string
		snap agentstats.Telemetry
		want float64
	}{
		{
			name: "zero prompt tokens",
			snap: agentstats.Telemetry{PromptTokensTotal: 0, CachedTokensTotal: 0},
			want: 0,
		},
		{
			name: "zero prompt tokens with non-zero cached",
			snap: agentstats.Telemetry{PromptTokensTotal: 0, CachedTokensTotal: 100},
			want: 0,
		},
		{
			name: "normal ratio",
			snap: agentstats.Telemetry{PromptTokensTotal: 1000, CachedTokensTotal: 750},
			want: 0.75,
		},
		{
			name: "exact 1.0",
			snap: agentstats.Telemetry{PromptTokensTotal: 500, CachedTokensTotal: 500},
			want: 1.0,
		},
		{
			name: "cached exceeds prompt clamped to 1.0",
			snap: agentstats.Telemetry{PromptTokensTotal: 500, CachedTokensTotal: 700},
			want: 1.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.snap.CacheHitRatio(); got != tc.want {
				t.Fatalf("CacheHitRatio() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestRecordAgentTurnAndTelemetrySnapshot(t *testing.T) {
	before := agentstats.TelemetrySnapshot()

	agentstats.RecordAgentTurn(1000, 800, false)
	agentstats.RecordAgentTurn(500, 200, true)
	// Negative token counts should be ignored safely without underflow.
	agentstats.RecordAgentTurn(-10, -5, false)

	after := agentstats.TelemetrySnapshot()

	if d := after.TurnsTotal - before.TurnsTotal; d != 3 {
		t.Fatalf("TurnsTotal delta = %d, want 3", d)
	}
	if d := after.PromptTokensTotal - before.PromptTokensTotal; d != 1500 {
		t.Fatalf("PromptTokensTotal delta = %d, want 1500", d)
	}
	if d := after.CachedTokensTotal - before.CachedTokensTotal; d != 1000 {
		t.Fatalf("CachedTokensTotal delta = %d, want 1000", d)
	}
	if d := after.PreemptedTotal - before.PreemptedTotal; d != 1 {
		t.Fatalf("PreemptedTotal delta = %d, want 1", d)
	}
	if ratio := after.CacheHitRatio(); ratio <= 0 || ratio > 1 {
		t.Fatalf("CacheHitRatio() = %v, want in (0, 1]", ratio)
	}
}

func TestRecordAgentTurnConcurrent(t *testing.T) {
	before := agentstats.TelemetrySnapshot()

	const goroutines = 16
	const turnsEach = 250

	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := range goroutines {
		go func(id int) {
			defer wg.Done()
			for i := range turnsEach {
				agentstats.RecordAgentTurn(100, 60, (id+i)%5 == 0)
			}
		}(g)
	}
	wg.Wait()

	after := agentstats.TelemetrySnapshot()

	wantTurns := uint64(goroutines * turnsEach)
	if d := after.TurnsTotal - before.TurnsTotal; d != wantTurns {
		t.Fatalf("TurnsTotal delta = %d, want %d", d, wantTurns)
	}
	if d := after.PromptTokensTotal - before.PromptTokensTotal; d != wantTurns*100 {
		t.Fatalf("PromptTokensTotal delta = %d, want %d", d, wantTurns*100)
	}
	if d := after.CachedTokensTotal - before.CachedTokensTotal; d != wantTurns*60 {
		t.Fatalf("CachedTokensTotal delta = %d, want %d", d, wantTurns*60)
	}
	wantPreempted := uint64(0)
	for g := range goroutines {
		for i := range turnsEach {
			if (g+i)%5 == 0 {
				wantPreempted++
			}
		}
	}
	if d := after.PreemptedTotal - before.PreemptedTotal; d != wantPreempted {
		t.Fatalf("PreemptedTotal delta = %d, want %d", d, wantPreempted)
	}
}
