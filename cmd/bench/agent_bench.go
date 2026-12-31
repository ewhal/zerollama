package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
)

const (
	defaultAgentTurns    = 4
	minAgentTurns        = 2
	defaultAgentPrefixKB = 16
	defaultAgentPredict  = 64
	defaultAgentTimeout  = 300
	agentProjectID       = "zerollama-bench"
	agentQoSClass        = "interactive"
)

// AgentBenchConfig configures a multi-turn coding-agent megaprompt benchmark.
type AgentBenchConfig struct {
	Model          string
	Host           string
	Turns          int
	PrefixKB       int
	MaxTokens      int
	Temperature    float64
	Seed           int
	NumCtx         int
	TimeoutSeconds int
	PromptCacheKey string
	JSONOutput     bool
	Debug          bool
}

// AgentTurnMetrics records per-turn latency and token throughput for one chat turn.
type AgentTurnMetrics struct {
	Turn               int     `json:"turn"`
	Phase              string  `json:"phase"`
	MessageCount       int     `json:"message_count"`
	TTFTMs             float64 `json:"ttft_ms"`
	TotalMs            float64 `json:"total_ms"`
	PromptEvalCount    int     `json:"prompt_eval_count"`
	CachedPromptTokens int     `json:"cached_prompt_tokens,omitempty"`
	PromptEvalMs       float64 `json:"prompt_eval_ms"`
	EvalCount          int     `json:"eval_count"`
	EvalMs             float64 `json:"eval_ms"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec"`
}

// AgentBenchSummary summarizes cold turn 1 vs warm turns 2..N sticky-prefix performance.
type AgentBenchSummary struct {
	ColdTTFTMs         float64 `json:"cold_ttft_ms"`
	WarmTTFTMs         float64 `json:"warm_ttft_ms"`
	TTFTSpeedup        float64 `json:"ttft_speedup"`
	ColdPromptEvalMs   float64 `json:"cold_prompt_eval_ms"`
	WarmPromptEvalMs   float64 `json:"warm_prompt_eval_ms"`
	PromptSpeedup      float64 `json:"prompt_speedup"`
	AvgDecodeTokPerSec float64 `json:"avg_decode_tok_per_sec"`
}

// AgentBenchResult holds the complete benchmark transcript metrics and summary for one model.
type AgentBenchResult struct {
	Model          string             `json:"model"`
	PromptCacheKey string             `json:"prompt_cache_key"`
	PrefixKB       int                `json:"prefix_kb"`
	PrefixBytes    int                `json:"prefix_bytes"`
	Turns          int                `json:"turns"`
	TurnMetrics    []AgentTurnMetrics `json:"turn_metrics"`
	Summary        AgentBenchSummary  `json:"summary"`
}

const agentSystemPromptPreamble = `You are ZerollamaCode, an autonomous senior software engineering agent working inside a large Go and C++ inference repository.

# Operating Rules
1. Always inspect existing code paths and test conventions before proposing edits.
2. Preserve wire compatibility on /api/chat, /api/generate, and /v1/chat/completions.
3. Never hold scheduler mutexes across network I/O, disk flushes, or blocking channel sends.
4. Keep patches minimal, deterministic, and verifiable under go test -race.
5. Prefer concise, concrete engineering answers referencing exact symbols and file paths.

# Available Tool Schemas
[
  {
    "name": "read_file",
    "description": "Read a contiguous line range from a repository file.",
    "parameters": {
      "type": "object",
      "required": ["path"],
      "properties": {
        "path": {"type": "string", "description": "Absolute or repo-relative file path."},
        "start_line": {"type": "integer", "minimum": 1},
        "end_line": {"type": "integer", "minimum": 1}
      }
    }
  },
  {
    "name": "edit_file",
    "description": "Apply exact search-and-replace edits to an existing source file.",
    "parameters": {
      "type": "object",
      "required": ["path", "target", "replacement"],
      "properties": {
        "path": {"type": "string"},
        "target": {"type": "string", "description": "Exact verbatim snippet to replace."},
        "replacement": {"type": "string", "description": "Complete drop-in replacement."}
      }
    }
  },
  {
    "name": "search_files",
    "description": "Search source files using regular expressions and optional glob filters.",
    "parameters": {
      "type": "object",
      "required": ["pattern"],
      "properties": {
        "pattern": {"type": "string"},
        "path": {"type": "string"},
        "glob": {"type": "string"},
        "max_results": {"type": "integer", "default": 50}
      }
    }
  },
  {
    "name": "run_command",
    "description": "Execute a build, lint, or test command in the repository workspace.",
    "parameters": {
      "type": "object",
      "required": ["command"],
      "properties": {
        "command": {"type": "string"},
        "timeout_seconds": {"type": "integer", "default": 120},
        "env": {"type": "object", "additionalProperties": {"type": "string"}}
      }
    }
  },
  {
    "name": "git_diff",
    "description": "Inspect staged or unstaged changes for specific paths.",
    "parameters": {
      "type": "object",
      "properties": {
        "paths": {"type": "array", "items": {"type": "string"}},
        "staged": {"type": "boolean", "default": false}
      }
    }
  }
]

# Indexed Workspace Architecture & Invariants
`

var agentUserPrompts = []string{
	"Inspect the scheduler queue invariants and summarize the primary lock ordering constraints in 2-3 concise bullet points.",
	"Given those constraints, propose a minimal diff to avoid holding the dispatch mutex while issuing a runner health probe.",
	"Write a compact table-driven unit test outline covering timeout, context cancellation, and concurrent queue draining.",
	"Check for any potential data race under go test -race and list the exact synchronization primitives needed.",
}

func agentUserPromptForTurn(turn int) string {
	if turn >= 1 && turn <= len(agentUserPrompts) {
		return agentUserPrompts[turn-1]
	}
	return fmt.Sprintf(
		"Follow-up audit turn %d: verify prefix-cache invalidation, backpressure accounting, and error propagation for the proposed scheduler patch in 2-3 concise bullet points.",
		turn,
	)
}

// buildAgentSystemPrompt deterministically builds a realistic coding-agent system prompt
// plus tool schema block sized to prefixKB KiB (prefixKB * 1024 ASCII bytes).
func buildAgentSystemPrompt(prefixKB int) string {
	targetBytes := prefixKB * 1024
	if targetBytes <= 0 {
		return ""
	}

	var b strings.Builder
	b.Grow(targetBytes)
	b.WriteString(agentSystemPromptPreamble)

	moduleIdx := 1
	for b.Len() < targetBytes {
		fmt.Fprintf(&b,
			"\n## Module %04d: server/sched_shard_%04d.go\n"+
				"- Lock order: schedMu -> slotMu -> cacheMu (never acquire schedMu while holding cacheMu).\n"+
				"- Cache key contract: sticky options.prompt_cache_key pins KV radix slot for interactive QoS threads.\n"+
				"- Health probe rule: release schedMu before runner.Ping(ctx); re-validate generation epoch after re-lock.\n"+
				"- Telemetry fields: prompt_eval_count, cached_prompt_tokens, prompt_eval_duration, eval_count, eval_duration.\n"+
				"- Failure handling: return http.StatusServiceUnavailable on queue saturation; cancel dangling stream contexts.\n"+
				"```go\n"+
				"func (s *Shard%04d) ReserveSlot(ctx context.Context, key string, qos string) (*SlotLease, error) {\n"+
				"    s.schedMu.Lock()\n"+
				"    epoch := s.epoch\n"+
				"    lease, ok := s.radix.LookupSticky(key)\n"+
				"    s.schedMu.Unlock()\n"+
				"    if ok && lease.Ready(ctx) {\n"+
				"        return lease.Bind(epoch, qos), nil\n"+
				"    }\n"+
				"    return s.allocateFreshSlot(ctx, key, qos, epoch)\n"+
				"}\n"+
				"```\n",
			moduleIdx, moduleIdx, moduleIdx,
		)
		moduleIdx++
	}

	prompt := b.String()
	if len(prompt) > targetBytes {
		prompt = prompt[:targetBytes]
	}
	return prompt
}

func generateAgentCacheKey() string {
	var buf [6]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return fmt.Sprintf("zerollama-bench-agent-%d", time.Now().UnixNano())
	}
	return "zerollama-bench-agent-" + hex.EncodeToString(buf[:])
}

func durationToMs(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}

func medianFloat64(vals []float64) float64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	sorted := slices.Clone(vals)
	slices.Sort(sorted)
	mid := n / 2
	if n%2 == 1 {
		return sorted[mid]
	}
	return (sorted[mid-1] + sorted[mid]) / 2.0
}

func computeAgentBenchSummary(turns []AgentTurnMetrics) AgentBenchSummary {
	if len(turns) == 0 {
		return AgentBenchSummary{}
	}

	summary := AgentBenchSummary{
		ColdTTFTMs:       turns[0].TTFTMs,
		ColdPromptEvalMs: turns[0].PromptEvalMs,
	}

	if len(turns) > 1 {
		warmTTFTs := make([]float64, 0, len(turns)-1)
		warmPrompts := make([]float64, 0, len(turns)-1)
		for _, t := range turns[1:] {
			warmTTFTs = append(warmTTFTs, t.TTFTMs)
			warmPrompts = append(warmPrompts, t.PromptEvalMs)
		}
		summary.WarmTTFTMs = medianFloat64(warmTTFTs)
		summary.WarmPromptEvalMs = medianFloat64(warmPrompts)
	}

	if summary.WarmTTFTMs > 0 {
		summary.TTFTSpeedup = summary.ColdTTFTMs / summary.WarmTTFTMs
	}
	if summary.WarmPromptEvalMs > 0 {
		summary.PromptSpeedup = summary.ColdPromptEvalMs / summary.WarmPromptEvalMs
	}

	var decodeSum float64
	var decodeCount int
	for _, t := range turns {
		if t.DecodeTokPerSec > 0 {
			decodeSum += t.DecodeTokPerSec
			decodeCount++
		}
	}
	if decodeCount > 0 {
		summary.AvgDecodeTokPerSec = decodeSum / float64(decodeCount)
	}

	return summary
}

// RunAgentBench executes a sequential multi-turn coding-agent benchmark against POST /api/chat.
func RunAgentBench(ctx context.Context, client *api.Client, cfg AgentBenchConfig) (*AgentBenchResult, error) {
	if strings.TrimSpace(cfg.Model) == "" {
		return nil, fmt.Errorf("agent bench: model is required")
	}
	if cfg.Turns < minAgentTurns {
		return nil, fmt.Errorf("agent bench: --agent-turns must be at least %d (got %d)", minAgentTurns, cfg.Turns)
	}
	if cfg.PrefixKB < 1 {
		return nil, fmt.Errorf("agent bench: --agent-prefix-kb must be at least 1 (got %d)", cfg.PrefixKB)
	}

	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultAgentPredict
	}
	timeoutSec := cfg.TimeoutSeconds
	if timeoutSec <= 0 {
		timeoutSec = defaultAgentTimeout
	}
	cacheKey := cfg.PromptCacheKey
	if cacheKey == "" {
		cacheKey = generateAgentCacheKey()
	}

	systemPrompt := buildAgentSystemPrompt(cfg.PrefixKB)
	messages := make([]api.Message, 0, 1+2*cfg.Turns)
	messages = append(messages, api.Message{
		Role:    "system",
		Content: systemPrompt,
	})

	turnResults := make([]AgentTurnMetrics, 0, cfg.Turns)

	for turn := 1; turn <= cfg.Turns; turn++ {
		messages = append(messages, api.Message{
			Role:    "user",
			Content: agentUserPromptForTurn(turn),
		})

		reqMessages := slices.Clone(messages)
		stream := true
		opts := map[string]any{
			"prompt_cache_key": cacheKey,
			"zerollama": map[string]any{
				"qos_class":  agentQoSClass,
				"project_id": agentProjectID,
			},
			"num_predict": maxTokens,
			"temperature": cfg.Temperature,
		}
		if cfg.Seed > 0 {
			opts["seed"] = cfg.Seed
		}
		if cfg.NumCtx > 0 {
			opts["num_ctx"] = cfg.NumCtx
		}

		req := &api.ChatRequest{
			Model:    cfg.Model,
			Messages: reqMessages,
			Stream:   &stream,
			Options:  opts,
		}

		turnCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutSec)*time.Second)
		turnStart := time.Now()

		var (
			ttft            time.Duration
			gotTTFT         bool
			doneReceived    bool
			finalMetrics    api.Metrics
			contentBuilder  strings.Builder
			thinkingBuilder strings.Builder
		)

		err := client.Chat(turnCtx, req, func(resp api.ChatResponse) error {
			if cfg.Debug {
				if resp.Message.Thinking != "" {
					fmt.Fprint(os.Stderr, resp.Message.Thinking)
				}
				if resp.Message.Content != "" {
					fmt.Fprint(os.Stderr, resp.Message.Content)
				}
			}

			if !gotTTFT && (resp.Message.Content != "" || resp.Message.Thinking != "") {
				ttft = time.Since(turnStart)
				gotTTFT = true
			}
			if resp.Message.Content != "" {
				contentBuilder.WriteString(resp.Message.Content)
			}
			if resp.Message.Thinking != "" {
				thinkingBuilder.WriteString(resp.Message.Thinking)
			}
			if resp.Done {
				doneReceived = true
				finalMetrics = resp.Metrics
			}
			return nil
		})
		totalElapsed := time.Since(turnStart)
		cancel()

		if cfg.Debug {
			fmt.Fprintln(os.Stderr)
		}

		if err != nil {
			return nil, fmt.Errorf("agent bench turn %d/%d failed: %w", turn, cfg.Turns, err)
		}
		if !doneReceived {
			return nil, fmt.Errorf("agent bench turn %d/%d failed: stream ended without done response", turn, cfg.Turns)
		}

		if !gotTTFT {
			ttft = totalElapsed
		}

		var decodeTokPerSec float64
		if finalMetrics.EvalCount > 0 && finalMetrics.EvalDuration > 0 {
			decodeTokPerSec = float64(finalMetrics.EvalCount) / finalMetrics.EvalDuration.Seconds()
		}

		phase := "warm"
		if turn == 1 {
			phase = "cold"
		}

		turnResults = append(turnResults, AgentTurnMetrics{
			Turn:               turn,
			Phase:              phase,
			MessageCount:       len(reqMessages),
			TTFTMs:             durationToMs(ttft),
			TotalMs:            durationToMs(totalElapsed),
			PromptEvalCount:    finalMetrics.PromptEvalCount,
			CachedPromptTokens: finalMetrics.CachedPromptTokens,
			PromptEvalMs:       durationToMs(finalMetrics.PromptEvalDuration),
			EvalCount:          finalMetrics.EvalCount,
			EvalMs:             durationToMs(finalMetrics.EvalDuration),
			DecodeTokPerSec:    decodeTokPerSec,
		})

		assistantContent := contentBuilder.String()
		assistantThinking := thinkingBuilder.String()
		if assistantContent == "" && assistantThinking != "" {
			assistantContent = assistantThinking
		}
		if assistantContent == "" {
			assistantContent = "Acknowledged."
		}
		messages = append(messages, api.Message{
			Role:     "assistant",
			Content:  assistantContent,
			Thinking: assistantThinking,
		})
	}

	return &AgentBenchResult{
		Model:          cfg.Model,
		PromptCacheKey: cacheKey,
		PrefixKB:       cfg.PrefixKB,
		PrefixBytes:    len(systemPrompt),
		Turns:          cfg.Turns,
		TurnMetrics:    turnResults,
		Summary:        computeAgentBenchSummary(turnResults),
	}, nil
}

// FormatAgentBenchTable writes a crisp aligned ASCII table and cold-vs-warm summary line.
func FormatAgentBenchTable(w io.Writer, res *AgentBenchResult) {
	fmt.Fprintf(w, "Agent Megaprompt Benchmark\n")
	fmt.Fprintf(w, "Model: %s | Prefix: %d KiB (%d B) | Turns: %d | CacheKey: %s\n\n",
		res.Model, res.PrefixKB, res.PrefixBytes, res.Turns, res.PromptCacheKey)

	fmt.Fprintf(w, "%4s  %-5s  %4s  %9s  %10s  %10s  %11s  %8s  %9s  %14s\n",
		"TURN", "PHASE", "MSGS", "TTFT (ms)", "TOTAL (ms)", "PROMPT TOK", "PROMPT (ms)", "EVAL TOK", "EVAL (ms)", "DECODE (tok/s)")
	fmt.Fprintf(w, "%4s  %-5s  %4s  %9s  %10s  %10s  %11s  %8s  %9s  %14s\n",
		"----", "-----", "----", "---------", "----------", "----------", "-----------", "--------", "---------", "--------------")

	for _, t := range res.TurnMetrics {
		fmt.Fprintf(w, "%4d  %-5s  %4d  %9.2f  %10.2f  %10d  %11.2f  %8d  %9.2f  %14.2f\n",
			t.Turn, t.Phase, t.MessageCount,
			t.TTFTMs, t.TotalMs,
			t.PromptEvalCount, t.PromptEvalMs,
			t.EvalCount, t.EvalMs,
			t.DecodeTokPerSec,
		)
	}

	s := res.Summary
	fmt.Fprintf(w, "\nSummary: Cold TTFT %.2f ms -> Warm TTFT %.2f ms (%.2fx) | Cold Prompt %.2f ms -> Warm Prompt %.2f ms (%.2fx) | Avg Decode %.2f tok/s\n",
		s.ColdTTFTMs, s.WarmTTFTMs, s.TTFTSpeedup,
		s.ColdPromptEvalMs, s.WarmPromptEvalMs, s.PromptSpeedup,
		s.AvgDecodeTokPerSec,
	)
}

// FormatAgentBenchJSON writes the benchmark result as indented JSON.
func FormatAgentBenchJSON(w io.Writer, res *AgentBenchResult) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(res)
}

// BenchmarkAgent runs the --agent benchmark from CLI flagOptions.
func BenchmarkAgent(fOpt flagOptions, explicitMaxTokens bool) error {
	if fOpt.host != nil && *fOpt.host != "" {
		if err := os.Setenv("OLLAMA_HOST", *fOpt.host); err != nil {
			return fmt.Errorf("couldn't set OLLAMA_HOST: %w", err)
		}
	}

	client, err := api.ClientFromEnvironment()
	if err != nil {
		return fmt.Errorf("couldn't create ollama client: %w", err)
	}

	var out io.Writer = os.Stdout
	if fOpt.outputFile != nil && *fOpt.outputFile != "" {
		f, err := os.OpenFile(*fOpt.outputFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			return fmt.Errorf("cannot open output file %s: %w", *fOpt.outputFile, err)
		}
		defer f.Close()
		out = f
	}

	turns := defaultAgentTurns
	if fOpt.agentTurns != nil {
		turns = *fOpt.agentTurns
	}
	prefixKB := defaultAgentPrefixKB
	if fOpt.agentPrefixKB != nil {
		prefixKB = *fOpt.agentPrefixKB
	}
	maxTokens := defaultAgentPredict
	if explicitMaxTokens && fOpt.maxTokens != nil && *fOpt.maxTokens > 0 {
		maxTokens = *fOpt.maxTokens
	}
	timeout := defaultAgentTimeout
	if fOpt.timeout != nil && *fOpt.timeout > 0 {
		timeout = *fOpt.timeout
	}
	var temperature float64
	if fOpt.temperature != nil {
		temperature = *fOpt.temperature
	}
	var seed int
	if fOpt.seed != nil {
		seed = *fOpt.seed
	}
	var numCtx int
	if fOpt.numCtx != nil {
		numCtx = *fOpt.numCtx
	}
	jsonOut := (fOpt.jsonOutput != nil && *fOpt.jsonOutput) || (fOpt.format != nil && *fOpt.format == "json")
	debug := fOpt.debug != nil && *fOpt.debug

	rawModels := ""
	if fOpt.models != nil {
		rawModels = *fOpt.models
	}
	models := strings.Split(rawModels, ",")
	results := make([]*AgentBenchResult, 0, len(models))

	for _, raw := range models {
		model := strings.TrimSpace(raw)
		if model == "" {
			continue
		}
		res, err := RunAgentBench(context.Background(), client, AgentBenchConfig{
			Model:          model,
			Turns:          turns,
			PrefixKB:       prefixKB,
			MaxTokens:      maxTokens,
			Temperature:    temperature,
			Seed:           seed,
			NumCtx:         numCtx,
			TimeoutSeconds: timeout,
			JSONOutput:     jsonOut,
			Debug:          debug,
		})
		if err != nil {
			return err
		}
		results = append(results, res)
	}

	if len(results) == 0 {
		return fmt.Errorf("agent bench: no models specified")
	}

	if jsonOut {
		if len(results) == 1 {
			return FormatAgentBenchJSON(out, results[0])
		}
		enc := json.NewEncoder(out)
		enc.SetIndent("", "  ")
		return enc.Encode(results)
	}

	for i, res := range results {
		if i > 0 {
			fmt.Fprintln(out)
		}
		FormatAgentBenchTable(out, res)
	}
	return nil
}
