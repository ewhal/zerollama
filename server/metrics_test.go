package server

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/agentstats"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

func TestMetricsHandlerSidecarAndAgentTelemetry(t *testing.T) {
	gin.SetMode(gin.TestMode)

	before := agentstats.TelemetrySnapshot()
	agentstats.RecordAgentTurn(1200, 900, false)
	agentstats.RecordAgentTurn(400, 100, true)
	after := agentstats.TelemetrySnapshot()

	pStopped := loopbackproc.New(loopbackproc.Config{Name: "neural-vad"})
	pReady := loopbackproc.New(loopbackproc.Config{
		Name:          "kokoro",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	t.Cleanup(func() {
		loopbackproc.DefaultRegistry.Unregister(pStopped)
		loopbackproc.DefaultRegistry.Unregister(pReady)
		pReady.Close()
		pStopped.Close()
	})

	if err := pReady.Start(context.Background(), startStatusSidecarHelper(false)); err != nil {
		t.Fatalf("pReady Start: %v", err)
	}
	if err := pReady.Wait(context.Background()); err != nil {
		t.Fatalf("pReady Wait: %v", err)
	}
	loopbackproc.DefaultRegistry.Register(pStopped)
	loopbackproc.DefaultRegistry.Register(pReady)

	time.Sleep(15 * time.Millisecond)

	s := Server{}
	w := createRequest(t, s.MetricsHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", w.Code)
	}
	if ct := w.Header().Get("Content-Type"); !strings.Contains(ct, "text/plain") {
		t.Fatalf("Content-Type = %q, want text/plain", ct)
	}

	body := w.Body.String()

	// Verify required HELP/TYPE headers and metric lines for sidecars.
	requiredLines := []string{
		"# TYPE zerollama_modality_sidecars_total gauge",
		"zerollama_modality_sidecars_total 2",
		"# TYPE zerollama_modality_sidecar_state gauge",
		`zerollama_modality_sidecar_state{name="kokoro",state="ready"} 1`,
		`zerollama_modality_sidecar_state{name="neural-vad",state="stopped"} 1`,
		"# TYPE zerollama_modality_sidecar_idle_seconds gauge",
		`zerollama_modality_sidecar_idle_seconds{name="neural-vad"} 0`,
		"# TYPE zerollama_agent_turns_total counter",
		fmt.Sprintf("zerollama_agent_turns_total %d", after.TurnsTotal),
		"# TYPE zerollama_agent_prompt_tokens_total counter",
		fmt.Sprintf("zerollama_agent_prompt_tokens_total %d", after.PromptTokensTotal),
		"# TYPE zerollama_agent_cached_tokens_total counter",
		fmt.Sprintf("zerollama_agent_cached_tokens_total %d", after.CachedTokensTotal),
		"# TYPE zerollama_agent_cache_hit_ratio gauge",
		fmt.Sprintf("zerollama_agent_cache_hit_ratio %g", after.CacheHitRatio()),
		"# TYPE zerollama_agent_preempted_total counter",
		fmt.Sprintf("zerollama_agent_preempted_total %d", after.PreemptedTotal),
	}
	for _, want := range requiredLines {
		if !strings.Contains(body, want) {
			t.Errorf("missing expected metric line %q in body:\n%s", want, body)
		}
	}

	// Verify delta sanity on agent counters.
	if after.TurnsTotal-before.TurnsTotal < 2 {
		t.Fatalf("expected TurnsTotal to advance by at least 2, before=%d after=%d", before.TurnsTotal, after.TurnsTotal)
	}

	// Verify ready sidecar idle seconds is a valid positive float.
	reIdle := regexp.MustCompile(`(?m)^zerollama_modality_sidecar_idle_seconds\{name="kokoro"\} ([0-9.eE+-]+)$`)
	m := reIdle.FindStringSubmatch(body)
	if len(m) != 2 {
		t.Fatalf("missing kokoro idle_seconds sample in body:\n%s", body)
	}
	idleVal, err := strconv.ParseFloat(m[1], 64)
	if err != nil || idleVal <= 0 {
		t.Fatalf("kokoro idle_seconds = %q (parsed %v, err %v), want > 0", m[1], idleVal, err)
	}

	// Validate every non-empty line conforms to Prometheus text exposition format.
	assertPrometheusTextFormat(t, body)
}

func TestWriteModalitySidecarMetricsEmptyRegistry(t *testing.T) {
	var b strings.Builder
	writeModalitySidecarMetrics(&b, loopbackproc.NewRegistry())
	got := b.String()

	if !strings.Contains(got, "zerollama_modality_sidecars_total 0\n") {
		t.Fatalf("expected zerollama_modality_sidecars_total 0, got:\n%s", got)
	}
	if strings.Contains(got, "zerollama_modality_sidecar_state{") {
		t.Fatalf("unexpected sidecar_state sample for empty registry:\n%s", got)
	}
	assertPrometheusTextFormat(t, got)
}

func TestWriteAgentTelemetryMetricsZeroSnapshot(t *testing.T) {
	var b strings.Builder
	writeAgentTelemetryMetrics(&b, agentstats.Telemetry{})
	got := b.String()

	for _, want := range []string{
		"zerollama_agent_turns_total 0\n",
		"zerollama_agent_prompt_tokens_total 0\n",
		"zerollama_agent_cached_tokens_total 0\n",
		"zerollama_agent_cache_hit_ratio 0\n",
		"zerollama_agent_preempted_total 0\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	assertPrometheusTextFormat(t, got)
}

func TestRecordAgentStatsResponseOutFeedsTelemetry(t *testing.T) {
	before := agentstats.TelemetrySnapshot()
	recordAgentStatsResponseOut(&inferenceAccessMeta{
		route:              "/v1/chat/completions",
		model:              "qwen3:8b",
		promptTokens:       2000,
		promptEvalCount:    500,
		cachedPromptTokens: 1500,
		doneReason:         "stop",
	})
	recordAgentStatsResponseOut(&inferenceAccessMeta{
		route:              "/api/chat",
		model:              "qwen3:8b",
		promptEvalCount:    300,
		cachedPromptTokens: 700,
		doneReason:         "preempted",
	})
	after := agentstats.TelemetrySnapshot()

	if got := after.TurnsTotal - before.TurnsTotal; got != 2 {
		t.Fatalf("turns delta = %d, want 2", got)
	}
	if got := after.PromptTokensTotal - before.PromptTokensTotal; got != 3000 {
		t.Fatalf("prompt tokens delta = %d, want 3000", got)
	}
	if got := after.CachedTokensTotal - before.CachedTokensTotal; got != 2200 {
		t.Fatalf("cached tokens delta = %d, want 2200", got)
	}
	if got := after.PreemptedTotal - before.PreemptedTotal; got != 1 {
		t.Fatalf("preempted delta = %d, want 1", got)
	}
}

var promSampleRe = regexp.MustCompile(`^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*"(,[a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*")*\})? [+-]?([0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?|NaN|\+Inf|-Inf)$`)

func assertPrometheusTextFormat(t *testing.T, body string) {
	t.Helper()
	for i, line := range strings.Split(body, "\n") {
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "# HELP ") || strings.HasPrefix(line, "# TYPE ") {
			continue
		}
		if !promSampleRe.MatchString(line) {
			t.Errorf("line %d does not match Prometheus exposition format: %q", i+1, line)
		}
	}
}
