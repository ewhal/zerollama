// Package agentstats writes JSONL diagnostics for MLX Gemma agent loops (Hermes, etc.).
// The log file is truncated on each serve start so operators get one session per restart.
package agentstats

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/version"
)

var (
	mu       sync.Mutex
	enabled  bool
	path     string
	file     *os.File
	enc      *json.Encoder
)

// Init opens the agent stats log for a new serve session. Any non-empty prior file
// is rotated to <path>.prev before writing serve_start (version, pid, …).
func Init(logPath string) error {
	mu.Lock()
	defer mu.Unlock()

	closeLocked()

	logPath = strings.TrimSpace(logPath)
	if logPath == "" || logPath == "0" || strings.EqualFold(logPath, "off") || strings.EqualFold(logPath, "false") {
		enabled = false
		path = ""
		return nil
	}

	if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
		return err
	}

	prevLog := rotatePreviousLog(logPath)

	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}

	enabled = true
	path = logPath
	file = f
	enc = json.NewEncoder(f)

	start := map[string]any{
		"ts":         time.Now().UTC().Format(time.RFC3339Nano),
		"event":      "serve_start",
		"path":       logPath,
		"version":    version.Version,
		"edge_build": version.IsEdgeBuild(),
		"pid":        os.Getpid(),
		"goos":       runtime.GOOS,
		"goarch":     runtime.GOARCH,
	}
	if prevLog != "" {
		start["previous_log"] = prevLog
	}
	if err := enc.Encode(start); err != nil {
		closeLocked()
		return err
	}
	return nil
}

// Path returns the active log path, or "" when disabled.
func Path() string {
	mu.Lock()
	defer mu.Unlock()
	if !enabled {
		return ""
	}
	return path
}

// Enabled reports whether agent stats logging is active.
func Enabled() bool {
	mu.Lock()
	defer mu.Unlock()
	return enabled
}

// Record appends one JSON object when the event matches agent/Gemma traffic filters.
func Record(event string, fields map[string]any) {
	if !shouldRecord(event, fields) {
		return
	}
	mu.Lock()
	defer mu.Unlock()
	if !enabled || enc == nil {
		return
	}
	row := map[string]any{
		"ts":    time.Now().UTC().Format(time.RFC3339Nano),
		"event": event,
	}
	for k, v := range fields {
		row[k] = v
	}
	_ = enc.Encode(row)
}

func shouldRecord(event string, fields map[string]any) bool {
	if strings.HasPrefix(event, "mlx_") {
		return true
	}
	if fields == nil {
		return false
	}
	if key, _ := fields["prompt_cache_key"].(string); strings.TrimSpace(key) != "" {
		return true
	}
	if model, _ := fields["model"].(string); isGemmaModel(model) {
		return true
	}
	return false
}

func isGemmaModel(model string) bool {
	return strings.Contains(strings.ToLower(strings.TrimSpace(model)), "gemma")
}

// rotatePreviousLog archives the prior session file so operators can compare runs
// across binary versions. Returns the archive path when a file was rotated.
func rotatePreviousLog(logPath string) string {
	info, err := os.Stat(logPath)
	if err != nil || info.Size() == 0 {
		return ""
	}
	archive := logPath + ".prev"
	_ = os.Remove(archive)
	if err := os.Rename(logPath, archive); err != nil {
		return ""
	}
	return archive
}

// Telemetry is a point-in-time snapshot of process-wide agent loop counters.
type Telemetry struct {
	TurnsTotal        uint64
	PromptTokensTotal uint64
	CachedTokensTotal uint64
	PreemptedTotal    uint64
}

// CacheHitRatio returns CachedTokensTotal / PromptTokensTotal clamped to [0, 1],
// or 0 when PromptTokensTotal == 0.
func (t Telemetry) CacheHitRatio() float64 {
	if t.PromptTokensTotal == 0 {
		return 0
	}
	ratio := float64(t.CachedTokensTotal) / float64(t.PromptTokensTotal)
	if ratio < 0 {
		return 0
	}
	if ratio > 1 {
		return 1
	}
	return ratio
}

var (
	telemetryTurnsTotal        atomic.Uint64
	telemetryPromptTokensTotal atomic.Uint64
	telemetryCachedTokensTotal atomic.Uint64
	telemetryPreemptedTotal    atomic.Uint64
)

// RecordAgentTurn updates lock-free process-wide agent loop telemetry counters.
// Non-positive token counts are ignored when accumulating totals so counters
// remain monotonic.
func RecordAgentTurn(promptTokens, cachedTokens int64, preempted bool) {
	telemetryTurnsTotal.Add(1)
	if promptTokens > 0 {
		telemetryPromptTokensTotal.Add(uint64(promptTokens))
	}
	if cachedTokens > 0 {
		telemetryCachedTokensTotal.Add(uint64(cachedTokens))
	}
	if preempted {
		telemetryPreemptedTotal.Add(1)
	}
}

// TelemetrySnapshot returns a lock-free snapshot of the process-wide agent
// telemetry counters.
func TelemetrySnapshot() Telemetry {
	return Telemetry{
		TurnsTotal:        telemetryTurnsTotal.Load(),
		PromptTokensTotal: telemetryPromptTokensTotal.Load(),
		CachedTokensTotal: telemetryCachedTokensTotal.Load(),
		PreemptedTotal:    telemetryPreemptedTotal.Load(),
	}
}

func closeLocked() {
	enabled = false
	path = ""
	enc = nil
	if file != nil {
		_ = file.Close()
		file = nil
	}
}
