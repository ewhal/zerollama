package cmd

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server"
	"github.com/ollama/ollama/server/sleepsteer"
)

func TestSleepSteerParseNeuronSpecs(t *testing.T) {
	t.Run("dense, expert, shared, mul, raw, and default dose", func(t *testing.T) {
		specs := []string{
			"L9.N7601:0.35",
			"L9.E3.N12:-0.2",
			"L12.S.N44:0.15",
			"L9.N7601:mul:0.5",
			"L9.N7601:raw:1.25",
			"L4.N10",
		}
		got, err := parseSleepSteerNeuronSpecs(specs, api.NeuronModeAdd, 0.4, api.DoseUnitLength)
		if err != nil {
			t.Fatalf("parseSleepSteerNeuronSpecs failed: %v", err)
		}
		if len(got) != 6 {
			t.Fatalf("got %d neurons, want 6", len(got))
		}

		// L9.N7601:0.35
		if got[0].ID != "L9.N7601" || *got[0].Layer != 9 || got[0].Expert != nil || *got[0].N != 7601 || got[0].Mode != api.NeuronModeAdd || got[0].Dose == nil || math.Abs(float64(*got[0].Dose)-0.35) > 1e-5 || got[0].DoseUnit != api.DoseUnitLength {
			t.Errorf("spec[0] mismatch: %+v", got[0])
		}
		// L9.E3.N12:-0.2
		if got[1].ID != "L9.E3.N12" || *got[1].Layer != 9 || got[1].Expert == nil || *got[1].Expert != 3 || *got[1].N != 12 || got[1].Dose == nil || math.Abs(float64(*got[1].Dose)-(-0.2)) > 1e-5 {
			t.Errorf("spec[1] mismatch: %+v", got[1])
		}
		// L12.S.N44:0.15
		if got[2].ID != "L12.S.N44" || *got[2].Layer != 12 || got[2].Expert == nil || *got[2].Expert != api.ExpertShared || *got[2].N != 44 {
			t.Errorf("spec[2] mismatch: %+v", got[2])
		}
		// L9.N7601:mul:0.5
		if got[3].ID != "L9.N7601" || got[3].Mode != api.NeuronModeMul || got[3].Dose == nil || math.Abs(float64(*got[3].Dose)-0.5) > 1e-5 || got[3].DoseUnit != "" || got[3].Raw != nil {
			t.Errorf("spec[3] mismatch: %+v", got[3])
		}
		// L9.N7601:raw:1.25
		if got[4].ID != "L9.N7601" || got[4].Mode != api.NeuronModeAdd || got[4].Raw == nil || math.Abs(float64(*got[4].Raw)-1.25) > 1e-5 || got[4].Dose != nil || got[4].DoseUnit != "" {
			t.Errorf("spec[4] mismatch: %+v", got[4])
		}
		// L4.N10 (uses default dose)
		if got[5].ID != "L4.N10" || got[5].Dose == nil || math.Abs(float64(*got[5].Dose)-0.4) > 1e-5 || got[5].DoseUnit != api.DoseUnitLength {
			t.Errorf("spec[5] mismatch: %+v", got[5])
		}
	})

	t.Run("invalid syntax rejected", func(t *testing.T) {
		badCases := [][]string{
			{"not-a-neuron:0.35"},
			{"L9.N7601:notanumber"},
			{"L9.N7601:bogus:0.5"},
			{"L9.N7601:mul:NaN"},
			{"L9.N7601:mul:Inf"},
			{"L9.N7601:add:0.5:extra"},
			{"L-1.N5:0.2"},
		}
		for _, tc := range badCases {
			if _, err := parseSleepSteerNeuronSpecs(tc, api.NeuronModeAdd, 0.35, api.DoseUnitLength); err == nil {
				t.Errorf("expected error for %v, got nil", tc)
			}
		}
	})

	t.Run("more than MaxNeuronPushes rejected", func(t *testing.T) {
		specs := []string{
			"L1.N1:0.1", "L1.N2:0.1", "L1.N3:0.1", "L1.N4:0.1",
			"L1.N5:0.1", "L1.N6:0.1", "L1.N7:0.1", "L1.N8:0.1",
			"L1.N9:0.1",
		}
		_, err := parseSleepSteerNeuronSpecs(specs, api.NeuronModeAdd, 0.35, api.DoseUnitLength)
		if err == nil || !strings.Contains(err.Error(), "maximum allowed is 8") {
			t.Fatalf("expected max-8 error, got %v", err)
		}
	})
}

func TestSleepSteerScoreProbeResponse(t *testing.T) {
	t.Run("all checks pass", func(t *testing.T) {
		p := sleepSteerProbe{
			Name:           "tcp",
			ExpectContains: []string{"SYN", "ACK"},
			ForbidContains: []string{"bullet", "1."},
			MinChars:       10,
			MaxChars:       120,
		}
		score, details := scoreProbeResponse(p, "Client sends syn, server replies syn-ack, client confirms ack.")
		if score != 1.0 {
			t.Fatalf("score = %v, want 1.0 (details: %s)", score, details)
		}
		if !strings.Contains(details, "6/6") {
			t.Errorf("unexpected details: %q", details)
		}
	})

	t.Run("partial checks pass across expect, forbid, max_chars, min_chars", func(t *testing.T) {
		p := sleepSteerProbe{
			Name:           "partial",
			ExpectContains: []string{"SYN", "ACK"},
			ForbidContains: []string{"1."},
			MaxChars:       20,
			MinChars:       5,
		}
		// Matches SYN (pass), misses ACK (fail), contains "1." (fail), len > 20 (fail), len >= 5 (pass) => 2/5 = 0.4
		score, details := scoreProbeResponse(p, "1. SYN message sent over the network")
		if math.Abs(score-0.4) > 1e-9 {
			t.Fatalf("score = %v, want 0.4 (details: %s)", score, details)
		}
		if !strings.Contains(details, "2/5") || !strings.Contains(details, `missing "ACK"`) || !strings.Contains(details, `forbidden "1."`) {
			t.Errorf("unexpected details: %q", details)
		}
	})

	t.Run("min_chars failure", func(t *testing.T) {
		p := sleepSteerProbe{
			Name:     "short",
			MinChars: 15,
		}
		score, details := scoreProbeResponse(p, "hi")
		if score != 0.0 {
			t.Fatalf("score = %v, want 0.0 (details: %s)", score, details)
		}
		if !strings.Contains(details, "min_chars") {
			t.Errorf("expected min_chars failure in details, got %q", details)
		}
	})

	t.Run("empty checks fallback to non-empty check", func(t *testing.T) {
		p := sleepSteerProbe{Name: "empty-rubric"}
		if s, _ := scoreProbeResponse(p, "hello world"); s != 1.0 {
			t.Errorf("non-empty score = %v, want 1.0", s)
		}
		if s, _ := scoreProbeResponse(p, "   \n\t "); s != 0.0 {
			t.Errorf("empty score = %v, want 0.0", s)
		}
	})
}

func TestSleepSteerConsolidateEndToEnd(t *testing.T) {
	var (
		mu             sync.Mutex
		sequence       []string
		baselineCalls  int
		candidateCalls int
		assessPayload  sleepSteerAssessRequest
		activateBody   map[string]any
		createdReq     sleepsteer.CreateCycleRequest
	)

	now := time.Now().UTC()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/cycles":
			if err := json.NewDecoder(r.Body).Decode(&createdReq); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			mu.Lock()
			sequence = append(sequence, "create")
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(sleepsteer.Cycle{
				CycleID:    "cyc-101",
				Namespace:  createdReq.Namespace,
				ModelName:  createdReq.ModelName,
				BlobDigest: "sha256:abcdef1234567890",
				Status:     sleepsteer.StatusCandidate,
				Source:     createdReq.Source,
				Notes:      createdReq.Notes,
				Neurons:    createdReq.Neurons,
				CreatedAt:  now,
				UpdatedAt:  now,
			})

		case r.Method == http.MethodPost && r.URL.Path == "/api/generate":
			var req struct {
				Model   string         `json:"model"`
				Prompt  string         `json:"prompt"`
				Stream  bool           `json:"stream"`
				Options map[string]any `json:"options"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			if req.Stream {
				t.Errorf("expected stream=false on /api/generate")
			}
			disabled, _ := req.Options["sleep_steer_disable"].(bool)
			if !disabled {
				t.Errorf("expected sleep_steer_disable=true on /api/generate, got options=%v", req.Options)
			}
			neuronsRaw, hasNeurons := req.Options["neurons"]
			mu.Lock()
			if !hasNeurons {
				baselineCalls++
				mu.Unlock()
				if strings.Contains(req.Prompt, "TCP") {
					// Verbose bullet list (>120 chars) that fails all 5 target probe checks (0/5 = 0.0)
					_ = json.NewEncoder(w).Encode(map[string]any{"response": "1. This is a very long bullet list explanation describing the networking protocol step by step without mentioning any of the standard three-way handshake flags at all."})
				} else {
					_ = json.NewEncoder(w).Encode(map[string]any{"response": "391"})
				}
				return
			}
			candidateCalls++
			mu.Unlock()

			if arr, ok := neuronsRaw.([]any); !ok || len(arr) != 1 {
				t.Errorf("expected 1 candidate neuron on /api/generate, got %#v", neuronsRaw)
			}
			if strings.Contains(req.Prompt, "TCP") {
				_ = json.NewEncoder(w).Encode(map[string]any{"response": "TCP uses SYN, SYN-ACK, and ACK to establish a connection."})
			} else {
				_ = json.NewEncoder(w).Encode(map[string]any{"response": "391"})
			}

		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/cycles/cyc-101/assess":
			if err := json.NewDecoder(r.Body).Decode(&assessPayload); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			mu.Lock()
			sequence = append(sequence, "assess")
			mu.Unlock()
			report := sleepsteer.EvaluateAssessment(assessPayload.TargetProbes, assessPayload.RetentionProbes, *assessPayload.Gate)
			_ = json.NewEncoder(w).Encode(sleepsteer.Cycle{
				CycleID:    "cyc-101",
				Namespace:  assessPayload.Namespace,
				ModelName:  createdReq.ModelName,
				BlobDigest: "sha256:abcdef1234567890",
				Status:     sleepsteer.StatusAssessed,
				Neurons:    createdReq.Neurons,
				Assessment: &report,
				CreatedAt:  now,
				UpdatedAt:  now,
			})

		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/cycles/cyc-101/activate":
			if err := json.NewDecoder(r.Body).Decode(&activateBody); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			mu.Lock()
			sequence = append(sequence, "activate")
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(sleepsteer.ActiveProfile{
				Namespace:        "ops",
				ActiveCycleID:    "cyc-101",
				ModelName:        createdReq.ModelName,
				BlobDigest:       "sha256:abcdef1234567890",
				Neurons:          createdReq.Neurons,
				PreviousCycleIDs: []string{"cyc-100"},
				ActivatedAt:      now,
			})

		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	t.Setenv("OLLAMA_HOST", ts.URL)

	dir := t.TempDir()
	targetPath := filepath.Join(dir, "target.json")
	retentionPath := filepath.Join(dir, "retention.json")

	targetJSON := `[
		{
			"name": "concise-tcp",
			"prompt": "Summarize TCP handshake in one sentence.",
			"expect_contains": ["SYN", "ACK"],
			"forbid_contains": ["bullet", "1."],
			"max_chars": 120,
			"held_out": true
		}
	]`
	retentionJSON := `[
		{
			"name": "math-retention",
			"prompt": "What is 17 * 23?",
			"expect_contains": ["391"]
		}
	]`
	if err := os.WriteFile(targetPath, []byte(targetJSON), 0o600); err != nil {
		t.Fatalf("write target probes: %v", err)
	}
	if err := os.WriteFile(retentionPath, []byte(retentionJSON), 0o600); err != nil {
		t.Fatalf("write retention probes: %v", err)
	}

	var out bytes.Buffer
	cmd := NewSleepCommand()
	cmd.SetOut(&out)
	cmd.SetErr(&out)
	cmd.SetArgs([]string{
		"steer", "consolidate", "qwen3:8b",
		"--namespace", "ops",
		"--neuron", "L9.N7601:0.35",
		"--prompts", targetPath,
		"--retention-prompts", retentionPath,
		"--min-target-gain", "0.5",
		"--max-retention-drop", "0.05",
		"--min-held-out", "1",
		"--notes", "concise operator tone",
		"--idempotency-key", "idem-1",
		"--parent", "cyc-100",
		"--auto-activate",
		"--json",
	})
	if err := cmd.Execute(); err != nil {
		t.Fatalf("consolidate failed: %v\noutput:\n%s", err, out.String())
	}

	var result sleepSteerConsolidateOutput
	if err := json.Unmarshal(out.Bytes(), &result); err != nil {
		t.Fatalf("invalid JSON output: %v\nraw:\n%s", err, out.String())
	}

	if gotSeq := strings.Join(sequence, "->"); gotSeq != "create->assess->activate" {
		t.Fatalf("lifecycle sequence = %q, want create->assess->activate", gotSeq)
	}
	if baselineCalls != 2 || candidateCalls != 2 {
		t.Errorf("generate calls: baseline=%d candidate=%d, want 2 and 2", baselineCalls, candidateCalls)
	}
	if createdReq.IdempotencyKey != "idem-1" || createdReq.ParentCycleID != "cyc-100" || createdReq.Notes != "concise operator tone" {
		t.Errorf("unexpected create request metadata: %+v", createdReq)
	}
	if !result.Activated || result.Active == nil || result.Active.ActiveCycleID != "cyc-101" {
		t.Errorf("expected cycle to be activated, got %+v", result)
	}
	if result.Cycle == nil || result.Cycle.Assessment == nil || !result.Cycle.Assessment.Passed {
		t.Errorf("expected passing assessment, got %+v", result.Cycle)
	}
	if result.Cycle.Assessment.TargetGain < 0.9 {
		t.Errorf("expected high target gain, got %v", result.Cycle.Assessment.TargetGain)
	}
	if result.Cycle.Assessment.RetentionDrop != 0 {
		t.Errorf("expected 0 retention drop, got %v", result.Cycle.Assessment.RetentionDrop)
	}
	if activateBody["namespace"] != "ops" || activateBody["force"] != false {
		t.Errorf("unexpected activate body: %+v", activateBody)
	}
}

func TestSleepSteerConsolidateDiscoverFallback(t *testing.T) {
	t.Run("discovers top-k channels from /api/atlas/<model>/discover", func(t *testing.T) {
		var createdReq sleepsteer.CreateCycleRequest
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/api/atlas/qwen3:8b/discover":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"layers": []map[string]any{
						{
							"layer": 9,
							"phase": "decode",
							"outliers": []map[string]any{
								{"n": 100, "std_ratio": 5.2},
								{"n": 7601, "std_ratio": 9.8},
							},
						},
						{
							"layer": 11,
							"phase": "decode",
							"outliers": []map[string]any{
								{"n": 404, "std_ratio": 7.5},
							},
						},
					},
				})
			case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/cycles":
				if err := json.NewDecoder(r.Body).Decode(&createdReq); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				w.WriteHeader(http.StatusCreated)
				_ = json.NewEncoder(w).Encode(sleepsteer.Cycle{
					CycleID:   "cyc-disc-1",
					Namespace: createdReq.Namespace,
					ModelName: createdReq.ModelName,
					Status:    sleepsteer.StatusCandidate,
					Source:    createdReq.Source,
					Neurons:   createdReq.Neurons,
				})
			default:
				http.NotFound(w, r)
			}
		}))
		defer ts.Close()
		t.Setenv("OLLAMA_HOST", ts.URL)

		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{
			"steer", "consolidate", "qwen3:8b",
			"--top-k", "2",
			"--dose", "0.25",
		})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("consolidate with discover failed: %v\n%s", err, out.String())
		}

		if createdReq.Source != "cli:discover" {
			t.Errorf("source = %q, want cli:discover", createdReq.Source)
		}
		if len(createdReq.Neurons) != 2 {
			t.Fatalf("expected 2 discovered neurons, got %d (%+v)", len(createdReq.Neurons), createdReq.Neurons)
		}
		if createdReq.Neurons[0].ID != "L9.N7601" || createdReq.Neurons[1].ID != "L11.N404" {
			t.Errorf("expected top-2 by std_ratio [L9.N7601, L11.N404], got [%s, %s]", createdReq.Neurons[0].ID, createdReq.Neurons[1].ID)
		}
		if !strings.Contains(out.String(), "cyc-disc-1") || !strings.Contains(out.String(), "L9.N7601") {
			t.Errorf("unexpected summary output:\n%s", out.String())
		}
	})

	t.Run("discover unavailable yields actionable error", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": "neuron observe is off"})
		}))
		defer ts.Close()
		t.Setenv("OLLAMA_HOST", ts.URL)

		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "consolidate", "qwen3:8b"})
		err := cmd.Execute()
		if err == nil {
			t.Fatal("expected error when discover returns 404")
		}
		if !strings.Contains(err.Error(), "--neuron") || !strings.Contains(err.Error(), "ZEROLLAMA_NEURON_OBSERVE=1") {
			t.Errorf("expected actionable error mentioning --neuron and ZEROLLAMA_NEURON_OBSERVE=1, got: %v", err)
		}
	})
}

func TestSleepSteerStatusActivateRollbackReset(t *testing.T) {
	l9, n7601 := 9, 7601
	dose := float32(0.35)
	sampleNeurons := []api.NeuronPushRequest{{
		ID:       "L9.N7601",
		Layer:    &l9,
		N:        &n7601,
		Mode:     api.NeuronModeAdd,
		Dose:     &dose,
		DoseUnit: api.DoseUnitLength,
	}}

	var (
		mu              sync.Mutex
		lastActivateReq map[string]any
		lastRollbackReq map[string]any
		lastResetReq    map[string]any
	)

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/api/sleep/steer/active":
			profile := &sleepsteer.ActiveProfile{
				Namespace:        "default",
				ActiveCycleID:    "cyc-42",
				ModelName:        "qwen3:8b",
				BlobDigest:       "sha256:1234567890abcdef1234567890abcdef",
				Neurons:          sampleNeurons,
				PreviousCycleIDs: []string{"cyc-41", "cyc-40"},
			}
			if ns := r.URL.Query().Get("namespace"); ns != "" {
				profile.Namespace = ns
				_ = json.NewEncoder(w).Encode(map[string]any{
					"namespace": ns,
					"active":    profile,
					"profiles":  []*sleepsteer.ActiveProfile{profile},
				})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"profiles": []*sleepsteer.ActiveProfile{profile},
			})

		case r.Method == http.MethodGet && r.URL.Path == "/api/sleep/steer/cycles":
			ns := r.URL.Query().Get("namespace")
			if ns == "" {
				ns = "default"
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"namespace": ns,
				"cycles": []*sleepsteer.Cycle{
					{
						CycleID:   "cyc-42",
						Namespace: ns,
						ModelName: "qwen3:8b",
						Status:    sleepsteer.StatusActive,
						Neurons:   sampleNeurons,
						Assessment: &sleepsteer.AssessmentReport{
							Passed:        true,
							TargetGain:    0.25,
							RetentionDrop: 0.01,
						},
					},
				},
			})

		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/cycles/cyc-42/activate":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			lastActivateReq = body
			mu.Unlock()
			forced, _ := body["force"].(bool)
			ns, _ := body["namespace"].(string)
			_ = json.NewEncoder(w).Encode(sleepsteer.ActiveProfile{
				Namespace:        ns,
				ActiveCycleID:    "cyc-42",
				ModelName:        "qwen3:8b",
				Neurons:          sampleNeurons,
				PreviousCycleIDs: []string{"cyc-41"},
				Forced:           forced,
			})

		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/rollback":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			lastRollbackReq = body
			mu.Unlock()
			ns, _ := body["namespace"].(string)
			_ = json.NewEncoder(w).Encode(sleepsteer.ActiveProfile{
				Namespace:        ns,
				ActiveCycleID:    "cyc-41",
				ModelName:        "qwen3:8b",
				Neurons:          sampleNeurons,
				PreviousCycleIDs: []string{"cyc-40"},
			})

		case r.Method == http.MethodPost && r.URL.Path == "/api/sleep/steer/reset":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			mu.Lock()
			lastResetReq = body
			mu.Unlock()
			ns, _ := body["namespace"].(string)
			reason, _ := body["reason"].(string)
			_ = json.NewEncoder(w).Encode(sleepsteer.ActiveProfile{
				Namespace:   ns,
				ResetReason: reason,
			})

		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)

	t.Run("status table output", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "status"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("status failed: %v", err)
		}
		got := out.String()
		for _, want := range []string{"NAMESPACE", "ACTIVE_CYCLE", "cyc-42", "sha256:1234567890ab", "CYCLE_ID", "+0.250", "0.010"} {
			if !strings.Contains(got, want) {
				t.Errorf("status table missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("status json output", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "status", "--namespace", "ops", "--json"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("status --json failed: %v", err)
		}
		var resp sleepSteerStatusOutput
		if err := json.Unmarshal(out.Bytes(), &resp); err != nil {
			t.Fatalf("invalid status JSON: %v\n%s", err, out.String())
		}
		if resp.Namespace != "ops" || resp.Active == nil || resp.Active.ActiveCycleID != "cyc-42" || len(resp.Cycles) != 1 {
			t.Errorf("unexpected status JSON: %+v", resp)
		}
	})

	t.Run("activate without force", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "activate", "cyc-42", "--namespace", "ops"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("activate failed: %v", err)
		}
		if lastActivateReq["namespace"] != "ops" || lastActivateReq["force"] != false {
			t.Errorf("unexpected activate request: %+v", lastActivateReq)
		}
		if !strings.Contains(out.String(), "Activated cycle cyc-42") || strings.Contains(out.String(), "forced=true") {
			t.Errorf("unexpected activate output: %q", out.String())
		}
	})

	t.Run("activate with force", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "activate", "cyc-42", "--namespace", "ops", "--force"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("activate --force failed: %v", err)
		}
		if lastActivateReq["force"] != true {
			t.Errorf("expected force=true, got %+v", lastActivateReq)
		}
		if !strings.Contains(out.String(), "forced=true") {
			t.Errorf("expected forced=true in output: %q", out.String())
		}
	})

	t.Run("rollback", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "rollback", "--namespace", "ops"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("rollback failed: %v", err)
		}
		if lastRollbackReq["namespace"] != "ops" {
			t.Errorf("unexpected rollback request: %+v", lastRollbackReq)
		}
		if !strings.Contains(out.String(), "Rolled back namespace ops to cycle cyc-41") {
			t.Errorf("unexpected rollback output: %q", out.String())
		}
	})

	t.Run("reset", func(t *testing.T) {
		var out bytes.Buffer
		cmd := NewSleepCommand()
		cmd.SetOut(&out)
		cmd.SetErr(&out)
		cmd.SetArgs([]string{"steer", "reset", "--namespace", "ops", "--reason", "operator emergency clear", "--json"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("reset failed: %v", err)
		}
		if lastResetReq["namespace"] != "ops" || lastResetReq["reason"] != "operator emergency clear" {
			t.Errorf("unexpected reset request: %+v", lastResetReq)
		}
		var profile sleepsteer.ActiveProfile
		if err := json.Unmarshal(out.Bytes(), &profile); err != nil {
			t.Fatalf("invalid reset JSON: %v\n%s", err, out.String())
		}
		if profile.Namespace != "ops" || profile.ResetReason != "operator emergency clear" {
			t.Errorf("unexpected reset profile: %+v", profile)
		}
	})
}

func TestSleepSteerRootCLIRegistration(t *testing.T) {
	root := NewCLI()
	subcommands := []string{"consolidate", "status", "activate", "rollback", "reset"}
	for _, sub := range subcommands {
		c, _, err := root.Find([]string{"sleep", "steer", sub})
		if err != nil || c == nil || c.Name() != sub {
			t.Fatalf("expected 'sleep steer %s' subcommand on root CLI, got cmd=%v err=%v", sub, c, err)
		}
	}
}

func TestSleepSteerLiveServerIntegration(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	srv := &server.Server{}
	handler, err := srv.GenerateRoutes(nil)
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}
	ts := httptest.NewServer(handler)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)

	runCLI := func(args ...string) (string, error) {
		var out bytes.Buffer
		c := NewSleepCommand()
		c.SetOut(&out)
		c.SetErr(&out)
		c.SetArgs(append([]string{"steer"}, args...))
		err := c.Execute()
		return out.String(), err
	}

	// 1. Consolidate cycle 1 (without prompts -> creates candidate cycle on real server)
	out, err := runCLI("consolidate", "qwen3:8b", "--namespace", "live-ns", "--neuron", "L9.N7601:0.35", "--notes", "cycle one", "--json")
	if err != nil {
		t.Fatalf("consolidate cycle 1 failed: %v\n%s", err, out)
	}
	var c1Res struct {
		Cycle *sleepsteer.Cycle `json:"cycle"`
	}
	if err := json.Unmarshal([]byte(out), &c1Res); err != nil || c1Res.Cycle == nil || c1Res.Cycle.CycleID == "" {
		t.Fatalf("decode consolidate 1 output: err=%v out=%s", err, out)
	}
	c1ID := c1Res.Cycle.CycleID

	// 2. Activate before assessment must fail (412)
	if _, err := runCLI("activate", c1ID, "--namespace", "live-ns"); err == nil {
		t.Fatalf("expected activate without assessment to fail")
	}

	// 3. Record passing assessment on real server
	assessBody := `{"namespace":"live-ns","target_probes":[{"name":"tone","baseline":0.3,"candidate":0.9}],"retention_probes":[{"name":"math","baseline":0.9,"candidate":0.9}]}`
	resp, err := http.Post(ts.URL+"/api/sleep/steer/cycles/"+c1ID+"/assess", "application/json", strings.NewReader(assessBody))
	if err != nil {
		t.Fatalf("POST assess: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST assess status = %d, want 200", resp.StatusCode)
	}

	// 4. Activate cycle 1 via CLI
	if out, err := runCLI("activate", c1ID, "--namespace", "live-ns", "--json"); err != nil {
		t.Fatalf("activate cycle 1 failed: %v\n%s", err, out)
	}

	// 5. Consolidate + force-activate cycle 2 via CLI
	out, err = runCLI("consolidate", "qwen3:8b", "--namespace", "live-ns", "--neuron", "L10.N1200:-0.2", "--parent", c1ID, "--json")
	if err != nil {
		t.Fatalf("consolidate cycle 2 failed: %v\n%s", err, out)
	}
	var c2Res struct {
		Cycle *sleepsteer.Cycle `json:"cycle"`
	}
	if err := json.Unmarshal([]byte(out), &c2Res); err != nil || c2Res.Cycle == nil || c2Res.Cycle.CycleID == "" {
		t.Fatalf("decode consolidate 2 output: err=%v out=%s", err, out)
	}
	c2ID := c2Res.Cycle.CycleID

	if out, err := runCLI("activate", c2ID, "--namespace", "live-ns", "--force", "--json"); err != nil {
		t.Fatalf("force-activate cycle 2 failed: %v\n%s", err, out)
	}

	// 6. Status shows cycle 2 active
	out, err = runCLI("status", "--namespace", "live-ns", "--json")
	if err != nil {
		t.Fatalf("status failed: %v\n%s", err, out)
	}
	if !strings.Contains(out, c2ID) {
		t.Fatalf("status output missing active cycle %s:\n%s", c2ID, out)
	}

	// 7. Rollback restores cycle 1
	out, err = runCLI("rollback", "--namespace", "live-ns", "--json")
	if err != nil {
		t.Fatalf("rollback failed: %v\n%s", err, out)
	}
	var rb sleepsteer.ActiveProfile
	if err := json.Unmarshal([]byte(out), &rb); err != nil {
		t.Fatalf("decode rollback: %v\n%s", err, out)
	}
	if rb.ActiveCycleID != c1ID {
		t.Fatalf("rollback active_cycle_id = %q, want %q", rb.ActiveCycleID, c1ID)
	}

	// 8. Reset clears fast memory cleanly
	out, err = runCLI("reset", "--namespace", "live-ns", "--reason", "integration test clear", "--json")
	if err != nil {
		t.Fatalf("reset failed: %v\n%s", err, out)
	}
	var rst sleepsteer.ActiveProfile
	if err := json.Unmarshal([]byte(out), &rst); err != nil {
		t.Fatalf("decode reset: %v\n%s", err, out)
	}
	if rst.ActiveCycleID != "" || len(rst.Neurons) != 0 || rst.ResetReason != "integration test clear" {
		t.Fatalf("unexpected reset profile: %+v", rst)
	}
}
