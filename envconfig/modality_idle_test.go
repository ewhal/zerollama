package envconfig

import (
	"context"
	"log/slog"
	"sync"
	"testing"
	"time"
)

type warnCaptureHandler struct {
	mu    sync.Mutex
	warns []string
}

func (h *warnCaptureHandler) Enabled(_ context.Context, level slog.Level) bool {
	return level >= slog.LevelWarn
}

func (h *warnCaptureHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	h.warns = append(h.warns, r.Message)
	h.mu.Unlock()
	return nil
}

func (h *warnCaptureHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *warnCaptureHandler) WithGroup(string) slog.Handler      { return h }

func (h *warnCaptureHandler) count() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.warns)
}

func TestModalityIdleTTL(t *testing.T) {
	cases := []struct {
		name     string
		val      string
		unset    bool
		want     time.Duration
		wantWarn bool
	}{
		{name: "unset", unset: true, want: 0},
		{name: "empty", val: "", want: 0},
		{name: "whitespace", val: "   ", want: 0},
		{name: "zero", val: "0", want: 0},
		{name: "zero duration", val: "0s", want: 0},
		{name: "off lowercase", val: "off", want: 0},
		{name: "off uppercase", val: "OFF", want: 0},
		{name: "false", val: "false", want: 0},
		{name: "False mixed", val: "False", want: 0},
		{name: "none", val: "none", want: 0},
		{name: "NONE", val: "NONE", want: 0},
		{name: "30s", val: "30s", want: 30 * time.Second},
		{name: "5m", val: "5m", want: 5 * time.Minute},
		{name: "10m", val: "10m", want: 10 * time.Minute},
		{name: "1h30m", val: "1h30m", want: 90 * time.Minute},
		{name: "quoted 5m", val: `"5m"`, want: 5 * time.Minute},
		{name: "negative seconds", val: "-5s", want: 0, wantWarn: true},
		{name: "negative minutes", val: "-10m", want: 0, wantWarn: true},
		{name: "invalid string", val: "notaduration", want: 0, wantWarn: true},
		{name: "bare number", val: "42", want: 0, wantWarn: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cap := &warnCaptureHandler{}
			prev := slog.Default()
			slog.SetDefault(slog.New(cap))
			t.Cleanup(func() { slog.SetDefault(prev) })

			if tc.unset {
				t.Setenv("ZEROLLAMA_MODALITY_IDLE_TTL", "")
			} else {
				t.Setenv("ZEROLLAMA_MODALITY_IDLE_TTL", tc.val)
			}

			got := ModalityIdleTTL()
			if got != tc.want {
				t.Fatalf("ModalityIdleTTL(%q) = %v, want %v", tc.val, got, tc.want)
			}
			gotWarn := cap.count() > 0
			if gotWarn != tc.wantWarn {
				t.Fatalf("ModalityIdleTTL(%q) warned=%v (count=%d), want %v", tc.val, gotWarn, cap.count(), tc.wantWarn)
			}
		})
	}
}
