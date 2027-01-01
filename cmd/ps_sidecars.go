package cmd

import (
	"context"
	"fmt"
	"io"
	"math"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
)

// formatSidecarTable renders supervised loopback modality sidecars as a
// clean tabwriter table (SIDECAR, STATE, PID, IDLE, URL).
func formatSidecarTable(w io.Writer, sidecars []api.ModalitySidecarStatus) {
	if w == nil || len(sidecars) == 0 {
		return
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "SIDECAR\tSTATE\tPID\tIDLE\tURL")
	for _, sc := range sidecars {
		name := sc.Name
		if name == "" {
			name = "-"
		}
		state := sc.State
		if state == "" {
			state = "-"
		}
		pid := "-"
		if sc.PID > 0 {
			pid = strconv.Itoa(sc.PID)
		}
		idle := formatSidecarIdle(sc.IdleSeconds)
		url := sc.BaseURL
		if url == "" {
			url = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", name, state, pid, idle, url)
	}
	_ = tw.Flush()
}

func formatSidecarIdle(secs float64) string {
	if secs <= 0 || math.IsNaN(secs) || math.IsInf(secs, 0) {
		return "-"
	}
	if secs < 1 {
		return "<1s"
	}
	total := int(math.Round(secs))
	if total < 60 {
		return fmt.Sprintf("%ds", total)
	}
	if total < 3600 {
		m := total / 60
		s := total % 60
		if s == 0 {
			return fmt.Sprintf("%dm", m)
		}
		return fmt.Sprintf("%dm%ds", m, s)
	}
	h := total / 3600
	m := (total % 3600) / 60
	if m == 0 {
		return fmt.Sprintf("%dh", h)
	}
	return fmt.Sprintf("%dh%dm", h, m)
}

// formatSleepSteerTable renders active Neural Sleep Steering profiles as a
// clean tabwriter table (NAMESPACE, MODEL, CYCLE, PUSHES, ROLLBACK, ACTIVATED).
func formatSleepSteerTable(w io.Writer, profiles []api.SleepSteerProfileStatus) {
	if w == nil || len(profiles) == 0 {
		return
	}
	fmt.Fprintln(w, "ACTIVE SLEEP STEERING")
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "NAMESPACE\tMODEL\tCYCLE\tPUSHES\tROLLBACK\tACTIVATED")
	for _, p := range profiles {
		ns := p.Namespace
		if ns == "" {
			ns = "-"
		}
		model := p.ModelName
		if model == "" {
			model = "-"
		}
		cycle := p.ActiveCycleID
		if cycle == "" {
			cycle = "-"
		}
		activated := format.HumanTime(p.ActivatedAt, "-")
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%d\t%s\n", ns, model, cycle, p.NeuronCount, p.RollbackDepth, activated)
	}
	_ = tw.Flush()
}

// printModalitySidecars queries GET /api/status on a best-effort basis and
// writes the live modality sidecars table and active sleep steering table to w
// when present. Errors (e.g. vanilla Ollama without /api/status) and empty
// lists return silently.
func printModalitySidecars(ctx context.Context, client *api.Client, w io.Writer) {
	if client == nil || w == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	statusCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	status, err := client.Status(statusCtx)
	if err != nil || status == nil {
		return
	}
	if len(status.ModalitySidecars) > 0 {
		fmt.Fprintln(w)
		formatSidecarTable(w, status.ModalitySidecars)
	}
	if len(status.SleepSteer) > 0 {
		fmt.Fprintln(w)
		formatSleepSteerTable(w, status.SleepSteer)
	}
}
