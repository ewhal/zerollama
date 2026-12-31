package main

import (
	"bytes"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

type capturedChatTurn struct {
	Model    string         `json:"model"`
	Messages []api.Message  `json:"messages"`
	Stream   *bool          `json:"stream"`
	Options  map[string]any `json:"options"`
}

func TestBuildAgentSystemPrompt_DeterministicAndSized(t *testing.T) {
	p1 := buildAgentSystemPrompt(16)
	p2 := buildAgentSystemPrompt(16)

	if p1 != p2 {
		t.Fatal("expected deterministic system prompt output")
	}
	if got, want := len(p1), 16*1024; got != want {
		t.Fatalf("expected %d bytes for 16 KiB prefix, got %d", want, got)
	}
	if !strings.Contains(p1, "Available Tool Schemas") || !strings.Contains(p1, "read_file") {
		t.Error("expected coding-agent tool schema block in system prompt")
	}

	// Verify small and large (1 MiB) sizing as well.
	small := buildAgentSystemPrompt(1)
	if len(small) != 1024 {
		t.Fatalf("expected 1024 bytes for 1 KiB prefix, got %d", len(small))
	}
	large := buildAgentSystemPrompt(1024)
	if len(large) != 1024*1024 {
		t.Fatalf("expected %d bytes for 1024 KiB prefix, got %d", 1024*1024, len(large))
	}
}

func TestComputeAgentBenchSummary_Math(t *testing.T) {
	turns := []AgentTurnMetrics{
		{Turn: 1, Phase: "cold", TTFTMs: 240.0, PromptEvalMs: 200.0, DecodeTokPerSec: 40.0},
		{Turn: 2, Phase: "warm", TTFTMs: 60.0, PromptEvalMs: 25.0, DecodeTokPerSec: 50.0},
		{Turn: 3, Phase: "warm", TTFTMs: 30.0, PromptEvalMs: 20.0, DecodeTokPerSec: 60.0},
		{Turn: 4, Phase: "warm", TTFTMs: 40.0, PromptEvalMs: 50.0, DecodeTokPerSec: 50.0},
	}

	s := computeAgentBenchSummary(turns)

	// Warm median of [60, 30, 40] = 40; speedup = 240 / 40 = 6.0.
	if s.ColdTTFTMs != 240.0 {
		t.Errorf("ColdTTFTMs = %.2f, want 240.00", s.ColdTTFTMs)
	}
	if s.WarmTTFTMs != 40.0 {
		t.Errorf("WarmTTFTMs = %.2f, want 40.00", s.WarmTTFTMs)
	}
	if math.Abs(s.TTFTSpeedup-6.0) > 1e-9 {
		t.Errorf("TTFTSpeedup = %.6f, want 6.0", s.TTFTSpeedup)
	}

	// Warm prompt median of [25, 20, 50] = 25; speedup = 200 / 25 = 8.0.
	if s.ColdPromptEvalMs != 200.0 {
		t.Errorf("ColdPromptEvalMs = %.2f, want 200.00", s.ColdPromptEvalMs)
	}
	if s.WarmPromptEvalMs != 25.0 {
		t.Errorf("WarmPromptEvalMs = %.2f, want 25.00", s.WarmPromptEvalMs)
	}
	if math.Abs(s.PromptSpeedup-8.0) > 1e-9 {
		t.Errorf("PromptSpeedup = %.6f, want 8.0", s.PromptSpeedup)
	}

	// Avg decode = (40 + 50 + 60 + 50) / 4 = 50.0.
	if math.Abs(s.AvgDecodeTokPerSec-50.0) > 1e-9 {
		t.Errorf("AvgDecodeTokPerSec = %.6f, want 50.0", s.AvgDecodeTokPerSec)
	}

	// Even number of warm turns: median is mean of middle two.
	evenTurns := []AgentTurnMetrics{
		{Turn: 1, Phase: "cold", TTFTMs: 100.0, PromptEvalMs: 90.0, DecodeTokPerSec: 30.0},
		{Turn: 2, Phase: "warm", TTFTMs: 20.0, PromptEvalMs: 10.0, DecodeTokPerSec: 40.0},
		{Turn: 3, Phase: "warm", TTFTMs: 30.0, PromptEvalMs: 20.0, DecodeTokPerSec: 50.0},
	}
	se := computeAgentBenchSummary(evenTurns)
	if se.WarmTTFTMs != 25.0 {
		t.Errorf("even WarmTTFTMs = %.2f, want 25.00", se.WarmTTFTMs)
	}
	if math.Abs(se.TTFTSpeedup-4.0) > 1e-9 {
		t.Errorf("even TTFTSpeedup = %.6f, want 4.0", se.TTFTSpeedup)
	}
	if se.WarmPromptEvalMs != 15.0 {
		t.Errorf("even WarmPromptEvalMs = %.2f, want 15.00", se.WarmPromptEvalMs)
	}
	if math.Abs(se.PromptSpeedup-6.0) > 1e-9 {
		t.Errorf("even PromptSpeedup = %.6f, want 6.0", se.PromptSpeedup)
	}
}

func TestRunAgentBench_StickyCacheKeyQoSAndStreamingTTFT(t *testing.T) {
	var (
		mu       sync.Mutex
		captured []capturedChatTurn
	)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			http.Error(w, "unexpected path: "+r.URL.Path, http.StatusNotFound)
			return
		}
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var req capturedChatTurn
		if err := json.Unmarshal(body, &req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		mu.Lock()
		captured = append(captured, req)
		turnIdx := len(captured)
		mu.Unlock()

		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)

		writeChunk := func(resp api.ChatResponse) {
			b, _ := json.Marshal(resp)
			w.Write(b)
			w.Write([]byte("\n"))
			if flusher != nil {
				flusher.Flush()
			}
		}

		// Simulate an initial status chunk with empty content (must NOT trigger TTFT).
		writeChunk(api.ChatResponse{
			Model:  req.Model,
			Status: "generating",
			Done:   false,
		})

		// Cold turn 1 takes noticeably longer before first token than warm turns 2..N.
		if turnIdx == 1 {
			time.Sleep(120 * time.Millisecond)
		} else {
			time.Sleep(15 * time.Millisecond)
		}

		// First non-empty chunk: test thinking chunk on turn 2 and content chunk otherwise.
		if turnIdx == 2 {
			writeChunk(api.ChatResponse{
				Model:   req.Model,
				Message: api.Message{Role: "assistant", Thinking: "Analyzing lock order..."},
				Done:    false,
			})
		} else {
			writeChunk(api.ChatResponse{
				Model:   req.Model,
				Message: api.Message{Role: "assistant", Content: "Turn reply part 1. "},
				Done:    false,
			})
		}

		time.Sleep(10 * time.Millisecond)

		promptEvalDur := 25 * time.Millisecond
		cachedTokens := 4000
		if turnIdx == 1 {
			promptEvalDur = 250 * time.Millisecond
			cachedTokens = 0
		}

		writeChunk(api.ChatResponse{
			Model:   req.Model,
			Message: api.Message{Role: "assistant", Content: "Final concise answer."},
			Done:    true,
			Metrics: api.Metrics{
				PromptEvalCount:    4000 + turnIdx*50,
				CachedPromptTokens: cachedTokens,
				PromptEvalDuration: promptEvalDur,
				EvalCount:          64,
				EvalDuration:       640 * time.Millisecond, // 100.0 tok/s
				TotalDuration:      promptEvalDur + 640*time.Millisecond,
			},
		})
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)
	client, err := api.ClientFromEnvironment()
	if err != nil {
		t.Fatalf("ClientFromEnvironment: %v", err)
	}

	res, err := RunAgentBench(t.Context(), client, AgentBenchConfig{
		Model:    "test-coder:7b",
		Turns:    4,
		PrefixKB: 8,
	})
	if err != nil {
		t.Fatalf("RunAgentBench failed: %v", err)
	}

	if res.Model != "test-coder:7b" {
		t.Errorf("Model = %q, want test-coder:7b", res.Model)
	}
	if res.PrefixKB != 8 || res.PrefixBytes != 8*1024 {
		t.Errorf("Prefix = %d KiB (%d B), want 8 KiB (%d B)", res.PrefixKB, res.PrefixBytes, 8*1024)
	}
	if !strings.HasPrefix(res.PromptCacheKey, "zerollama-bench-agent-") {
		t.Errorf("unexpected PromptCacheKey: %q", res.PromptCacheKey)
	}
	if len(res.TurnMetrics) != 4 {
		t.Fatalf("got %d turn metrics, want 4", len(res.TurnMetrics))
	}

	mu.Lock()
	defer mu.Unlock()
	if len(captured) != 4 {
		t.Fatalf("server received %d requests, want 4", len(captured))
	}

	var firstCacheKey string
	for i, req := range captured {
		if req.Stream == nil || !*req.Stream {
			t.Errorf("turn %d: expected stream=true", i+1)
		}

		// Messages grow by 2 each turn: 2, 4, 6, 8.
		wantMsgs := 2 * (i + 1)
		if len(req.Messages) != wantMsgs {
			t.Errorf("turn %d: len(messages) = %d, want %d", i+1, len(req.Messages), wantMsgs)
		}
		if req.Messages[0].Role != "system" || len(req.Messages[0].Content) != 8*1024 {
			t.Errorf("turn %d: unexpected system message role=%q len=%d", i+1, req.Messages[0].Role, len(req.Messages[0].Content))
		}
		if i > 0 && req.Messages[0].Content != captured[0].Messages[0].Content {
			t.Errorf("turn %d: system prompt prefix drifted across turns", i+1)
		}
		if i > 0 {
			// Prior assistant reply must be appended before the new user prompt.
			prevAssistant := req.Messages[len(req.Messages)-2]
			if prevAssistant.Role != "assistant" || prevAssistant.Content == "" {
				t.Errorf("turn %d: expected non-empty assistant message at index %d, got %+v", i+1, len(req.Messages)-2, prevAssistant)
			}
		}

		// Sticky prompt_cache_key identical across all turns.
		key, ok := req.Options["prompt_cache_key"].(string)
		if !ok || key == "" {
			t.Fatalf("turn %d: missing options.prompt_cache_key", i+1)
		}
		if i == 0 {
			firstCacheKey = key
		} else if key != firstCacheKey {
			t.Errorf("turn %d: prompt_cache_key=%q differs from turn 1 %q", i+1, key, firstCacheKey)
		}
		if key != res.PromptCacheKey {
			t.Errorf("turn %d: prompt_cache_key=%q differs from result %q", i+1, key, res.PromptCacheKey)
		}

		// options.zerollama.qos_class == "interactive" & project_id == "zerollama-bench".
		z, ok := req.Options["zerollama"].(map[string]any)
		if !ok {
			t.Fatalf("turn %d: missing options.zerollama map", i+1)
		}
		if got := z["qos_class"]; got != "interactive" {
			t.Errorf("turn %d: options.zerollama.qos_class = %v, want interactive", i+1, got)
		}
		if got := z["project_id"]; got != "zerollama-bench" {
			t.Errorf("turn %d: options.zerollama.project_id = %v, want zerollama-bench", i+1, got)
		}

		// Default num_predict capped at 64.
		if got, ok := req.Options["num_predict"].(float64); !ok || int(got) != defaultAgentPredict {
			t.Errorf("turn %d: options.num_predict = %v, want %d", i+1, req.Options["num_predict"], defaultAgentPredict)
		}
	}

	// Verify streaming TTFT timing and speedup math.
	if res.Summary.ColdTTFTMs < 100 {
		t.Errorf("ColdTTFTMs = %.2f ms, expected >= 100 ms", res.Summary.ColdTTFTMs)
	}
	if res.Summary.WarmTTFTMs <= 0 || res.Summary.WarmTTFTMs >= res.Summary.ColdTTFTMs {
		t.Errorf("expected 0 < WarmTTFTMs (%.2f) < ColdTTFTMs (%.2f)", res.Summary.WarmTTFTMs, res.Summary.ColdTTFTMs)
	}
	if res.Summary.TTFTSpeedup < 2.0 {
		t.Errorf("TTFTSpeedup = %.2fx, expected >= 2.0x (cold=%.2fms, warm=%.2fms)",
			res.Summary.TTFTSpeedup, res.Summary.ColdTTFTMs, res.Summary.WarmTTFTMs)
	}
	if math.Abs(res.Summary.ColdPromptEvalMs-250.0) > 1e-6 {
		t.Errorf("ColdPromptEvalMs = %.2f, want 250.00", res.Summary.ColdPromptEvalMs)
	}
	if math.Abs(res.Summary.WarmPromptEvalMs-25.0) > 1e-6 {
		t.Errorf("WarmPromptEvalMs = %.2f, want 25.00", res.Summary.WarmPromptEvalMs)
	}
	if math.Abs(res.Summary.PromptSpeedup-10.0) > 1e-6 {
		t.Errorf("PromptSpeedup = %.4f, want 10.0", res.Summary.PromptSpeedup)
	}
	if math.Abs(res.Summary.AvgDecodeTokPerSec-100.0) > 1e-6 {
		t.Errorf("AvgDecodeTokPerSec = %.4f, want 100.0", res.Summary.AvgDecodeTokPerSec)
	}
	for _, tm := range res.TurnMetrics {
		if tm.TotalMs < tm.TTFTMs {
			t.Errorf("turn %d: TotalMs (%.2f) < TTFTMs (%.2f)", tm.Turn, tm.TotalMs, tm.TTFTMs)
		}
	}
}

func TestAgentBench_TableAndJSONOutputs(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		resp := api.ChatResponse{
			Model:   "qwen2.5-coder:7b",
			Message: api.Message{Role: "assistant", Content: "Looks good."},
			Done:    true,
			Metrics: api.Metrics{
				PromptEvalCount:    2048,
				PromptEvalDuration: 80 * time.Millisecond,
				EvalCount:          32,
				EvalDuration:       320 * time.Millisecond,
				TotalDuration:      400 * time.Millisecond,
			},
		}
		b, _ := json.Marshal(resp)
		w.Write(b)
		w.Write([]byte("\n"))
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	t.Run("table", func(t *testing.T) {
		fOpt := createTestFlagOptions()
		model := "qwen2.5-coder:7b"
		agent := true
		turns := 3
		prefixKB := 4
		jsonOut := false
		fOpt.models = &model
		fOpt.agent = &agent
		fOpt.agentTurns = &turns
		fOpt.agentPrefixKB = &prefixKB
		fOpt.jsonOutput = &jsonOut

		output := captureOutput(func() {
			if err := BenchmarkAgent(fOpt, false); err != nil {
				t.Errorf("BenchmarkAgent(table) failed: %v", err)
			}
		})

		for _, want := range []string{
			"Agent Megaprompt Benchmark",
			"Model: qwen2.5-coder:7b",
			"Prefix: 4 KiB (4096 B)",
			"TURN",
			"TTFT (ms)",
			"DECODE (tok/s)",
			"cold",
			"warm",
			"Summary: Cold TTFT",
			"Avg Decode 100.00 tok/s",
		} {
			if !strings.Contains(output, want) {
				t.Errorf("table output missing %q:\n%s", want, output)
			}
		}
	})

	t.Run("json", func(t *testing.T) {
		fOpt := createTestFlagOptions()
		model := "qwen2.5-coder:7b"
		agent := true
		turns := 3
		prefixKB := 4
		jsonOut := true
		fOpt.models = &model
		fOpt.agent = &agent
		fOpt.agentTurns = &turns
		fOpt.agentPrefixKB = &prefixKB
		fOpt.jsonOutput = &jsonOut

		output := captureOutput(func() {
			if err := BenchmarkAgent(fOpt, false); err != nil {
				t.Errorf("BenchmarkAgent(json) failed: %v", err)
			}
		})

		var parsed AgentBenchResult
		if err := json.Unmarshal([]byte(output), &parsed); err != nil {
			t.Fatalf("failed to parse JSON output: %v\nraw:\n%s", err, output)
		}
		if parsed.Model != "qwen2.5-coder:7b" {
			t.Errorf("parsed.Model = %q, want qwen2.5-coder:7b", parsed.Model)
		}
		if parsed.Turns != 3 || len(parsed.TurnMetrics) != 3 {
			t.Errorf("parsed turns=%d len(turn_metrics)=%d, want 3", parsed.Turns, len(parsed.TurnMetrics))
		}
		if parsed.PrefixKB != 4 || parsed.PrefixBytes != 4096 {
			t.Errorf("parsed prefix=%d KiB (%d B), want 4 KiB (4096 B)", parsed.PrefixKB, parsed.PrefixBytes)
		}
		if math.Abs(parsed.Summary.AvgDecodeTokPerSec-100.0) > 1e-6 {
			t.Errorf("parsed AvgDecodeTokPerSec = %.2f, want 100.00", parsed.Summary.AvgDecodeTokPerSec)
		}
	})
}

func TestFormatAgentBenchTableAndJSON_Direct(t *testing.T) {
	res := &AgentBenchResult{
		Model:          "llama3.2:3b",
		PromptCacheKey: "zerollama-bench-agent-deadbeefcafe",
		PrefixKB:       16,
		PrefixBytes:    16384,
		Turns:          2,
		TurnMetrics: []AgentTurnMetrics{
			{Turn: 1, Phase: "cold", MessageCount: 2, TTFTMs: 200.5, TotalMs: 450.25, PromptEvalCount: 4096, PromptEvalMs: 180.0, EvalCount: 64, EvalMs: 256.0, DecodeTokPerSec: 250.0},
			{Turn: 2, Phase: "warm", MessageCount: 4, TTFTMs: 25.0, TotalMs: 280.0, PromptEvalCount: 4160, PromptEvalMs: 18.0, EvalCount: 64, EvalMs: 256.0, DecodeTokPerSec: 250.0},
		},
		Summary: AgentBenchSummary{
			ColdTTFTMs:         200.5,
			WarmTTFTMs:         25.0,
			TTFTSpeedup:        8.02,
			ColdPromptEvalMs:   180.0,
			WarmPromptEvalMs:   18.0,
			PromptSpeedup:      10.0,
			AvgDecodeTokPerSec: 250.0,
		},
	}

	var tableBuf bytes.Buffer
	FormatAgentBenchTable(&tableBuf, res)
	tableStr := tableBuf.String()
	if !strings.Contains(tableStr, "8.02x") || !strings.Contains(tableStr, "10.00x") {
		t.Errorf("expected speedups in table summary:\n%s", tableStr)
	}

	var jsonBuf bytes.Buffer
	if err := FormatAgentBenchJSON(&jsonBuf, res); err != nil {
		t.Fatalf("FormatAgentBenchJSON failed: %v", err)
	}
	var roundTrip AgentBenchResult
	if err := json.Unmarshal(jsonBuf.Bytes(), &roundTrip); err != nil {
		t.Fatalf("JSON round-trip failed: %v", err)
	}
	if roundTrip.PromptCacheKey != res.PromptCacheKey || roundTrip.Summary.PromptSpeedup != 10.0 {
		t.Errorf("unexpected JSON round-trip result: %+v", roundTrip)
	}
}

func TestRunAgentBench_ValidationAndServerErrors(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"internal server failure"}`, http.StatusInternalServerError)
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)
	client, err := api.ClientFromEnvironment()
	if err != nil {
		t.Fatalf("ClientFromEnvironment: %v", err)
	}

	t.Run("turns_less_than_2", func(t *testing.T) {
		for _, badTurns := range []int{-1, 0, 1} {
			_, err := RunAgentBench(t.Context(), client, AgentBenchConfig{
				Model:    "test-model",
				Turns:    badTurns,
				PrefixKB: 16,
			})
			if err == nil {
				t.Errorf("expected error for turns=%d, got nil", badTurns)
			} else if !strings.Contains(err.Error(), "--agent-turns") {
				t.Errorf("expected --agent-turns error for turns=%d, got: %v", badTurns, err)
			}
		}
	})

	t.Run("prefix_kb_invalid", func(t *testing.T) {
		_, err := RunAgentBench(t.Context(), client, AgentBenchConfig{
			Model:    "test-model",
			Turns:    2,
			PrefixKB: 0,
		})
		if err == nil || !strings.Contains(err.Error(), "--agent-prefix-kb") {
			t.Errorf("expected --agent-prefix-kb error, got: %v", err)
		}
	})

	t.Run("server_http_500", func(t *testing.T) {
		_, err := RunAgentBench(t.Context(), client, AgentBenchConfig{
			Model:    "test-model",
			Turns:    2,
			PrefixKB: 4,
		})
		if err == nil {
			t.Fatal("expected error on HTTP 500, got nil")
		}
		if !strings.Contains(err.Error(), "500") && !strings.Contains(err.Error(), "internal server failure") {
			t.Errorf("expected HTTP 500 error details, got: %v", err)
		}
	})

	t.Run("server_http_500_empty_body", func(t *testing.T) {
		emptyServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer emptyServer.Close()

		t.Setenv("OLLAMA_HOST", emptyServer.URL)
		emptyClient, err := api.ClientFromEnvironment()
		if err != nil {
			t.Fatalf("ClientFromEnvironment: %v", err)
		}

		_, err = RunAgentBench(t.Context(), emptyClient, AgentBenchConfig{
			Model:    "test-model",
			Turns:    2,
			PrefixKB: 4,
		})
		if err == nil {
			t.Fatal("expected error on empty HTTP 500, got nil")
		}
	})
}
