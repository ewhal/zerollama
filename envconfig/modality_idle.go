package envconfig

import (
	"log/slog"
	"strings"
	"time"
)

// ModalityIdleTTL returns the idle eviction timeout for audio modality sidecars
// (whisper-server, qwen3-asr, kokoro, neural-vad) from ZEROLLAMA_MODALITY_IDLE_TTL.
//
// Empty, "0", "off", "false", and "none" disable idle eviction and return 0.
// Negative or unparseable values log a warning and return 0.
func ModalityIdleTTL() time.Duration {
	raw := strings.TrimSpace(Var("ZEROLLAMA_MODALITY_IDLE_TTL"))
	switch strings.ToLower(raw) {
	case "", "0", "off", "false", "none":
		return 0
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		slog.Warn("invalid ZEROLLAMA_MODALITY_IDLE_TTL, disabling idle eviction", "value", raw, "error", err)
		return 0
	}
	if d < 0 {
		slog.Warn("negative ZEROLLAMA_MODALITY_IDLE_TTL, disabling idle eviction", "value", raw)
		return 0
	}
	return d
}
