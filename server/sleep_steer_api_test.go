package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/server/sleepsteer"
	"github.com/ollama/ollama/types/model"
)

func newTestSleepSteerRouter(t *testing.T) (*Server, *gin.Engine, *sleepsteer.Store) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	store, err := sleepsteer.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	s := &Server{sleepSteer: store}
	r := gin.New()
	s.registerSleepSteerRoutes(r)
	return s, r, store
}

func doSleepSteerJSON(t *testing.T, r http.Handler, method, target string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		if raw, ok := body.(string); ok {
			buf.WriteString(raw)
		} else {
			if err := json.NewEncoder(&buf).Encode(body); err != nil {
				t.Fatalf("encode request body: %v", err)
			}
		}
	}
	req := httptest.NewRequest(method, target, &buf)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	return w
}

func sleepSteerIntPtr(v int) *int             { return &v }
func sleepSteerFloat32Ptr(v float32) *float32 { return &v }

func TestSleepSteerHTTPLifecycle(t *testing.T) {
	_, r, _ := newTestSleepSteerRouter(t)

	// Empty list returns [] rather than null.
	w := doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/cycles", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("empty list status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	if !bytes.Contains(w.Body.Bytes(), []byte(`"cycles":[]`)) {
		t.Fatalf("expected non-null empty cycles slice, got %s", w.Body.String())
	}

	// Empty active inspection: without namespace and with namespace.
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("active (all) status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var allActive map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &allActive); err != nil {
		t.Fatalf("unmarshal active (all): %v", err)
	}
	if _, hasActiveKey := allActive["active"]; hasActiveKey {
		t.Fatalf("expected active key omitted when namespace query param omitted, got %s", w.Body.String())
	}
	if profiles, ok := allActive["profiles"].([]any); !ok || len(profiles) != 0 {
		t.Fatalf("expected empty profiles slice, got %s", w.Body.String())
	}

	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active?namespace=default", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("active (default) status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var nsActive map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &nsActive); err != nil {
		t.Fatalf("unmarshal active (default): %v", err)
	}
	if nsActive["namespace"] != "default" {
		t.Fatalf("namespace = %v, want default", nsActive["namespace"])
	}
	if val, exists := nsActive["active"]; !exists || val != nil {
		t.Fatalf("expected active: null when inactive, got %s", w.Body.String())
	}

	// Create cycle 1 (using convenience "model" alias) -> 201 Created.
	createPayload1 := map[string]any{
		"model":           "qwen3:8b",
		"blob_digest":     "sha256:aaa111",
		"idempotency_key": "idem-1",
		"source":          "wake-observer",
		"notes":           "concise tone",
		"neurons": []map[string]any{
			{"layer": 9, "n": 7601, "raw": 0.35, "mode": "add"},
		},
	}
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", createPayload1)
	if w.Code != http.StatusCreated {
		t.Fatalf("create cycle 1 status = %d, want 201; body=%s", w.Code, w.Body.String())
	}
	if w.Header().Get("X-SleepSteer-Replayed") != "" {
		t.Fatalf("unexpected X-SleepSteer-Replayed on fresh create: %q", w.Header().Get("X-SleepSteer-Replayed"))
	}
	var c1 sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c1); err != nil {
		t.Fatalf("unmarshal cycle 1: %v", err)
	}
	if c1.CycleID == "" || c1.ModelName != "qwen3:8b" || c1.Status != sleepsteer.StatusCandidate || c1.Namespace != "default" {
		t.Fatalf("unexpected cycle 1: %+v", c1)
	}

	// Idempotent replay -> 200 OK + X-SleepSteer-Replayed: true.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", createPayload1)
	if w.Code != http.StatusOK {
		t.Fatalf("idempotent replay status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	if w.Header().Get("X-SleepSteer-Replayed") != "true" {
		t.Fatalf("X-SleepSteer-Replayed = %q, want true", w.Header().Get("X-SleepSteer-Replayed"))
	}
	var c1Replay sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c1Replay); err != nil {
		t.Fatalf("unmarshal replay: %v", err)
	}
	if c1Replay.CycleID != c1.CycleID {
		t.Fatalf("replay cycle_id = %q, want %q", c1Replay.CycleID, c1.CycleID)
	}

	// Idempotency conflict -> 409 Conflict.
	conflictPayload := map[string]any{
		"model_name":      "qwen3:8b",
		"blob_digest":     "sha256:aaa111",
		"idempotency_key": "idem-1",
		"notes":           "different notes",
		"neurons": []map[string]any{
			{"layer": 9, "n": 7601, "raw": 0.35, "mode": "add"},
		},
	}
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", conflictPayload)
	if w.Code != http.StatusConflict {
		t.Fatalf("idempotency conflict status = %d, want 409; body=%s", w.Code, w.Body.String())
	}

	// Get cycle -> 200 OK; missing cycle -> 404 Not Found.
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/cycles/"+c1.CycleID, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("get cycle status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/cycles/cyc_does_not_exist", nil)
	if w.Code != http.StatusNotFound {
		t.Fatalf("get missing cycle status = %d, want 404; body=%s", w.Code, w.Body.String())
	}

	// Activating unassessed cycle -> 412 Precondition Failed.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/activate", nil)
	if w.Code != http.StatusPreconditionFailed {
		t.Fatalf("activate unassessed status = %d, want 412; body=%s", w.Code, w.Body.String())
	}

	// Assess with empty target_probes -> 400 Bad Request.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/assess", map[string]any{
		"target_probes": []any{},
	})
	if w.Code != http.StatusBadRequest {
		t.Fatalf("assess empty target_probes status = %d, want 400; body=%s", w.Code, w.Body.String())
	}

	// Assess failing -> 200 OK with status=failed, then activate -> 412 Precondition Failed.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/assess", map[string]any{
		"target_probes": []map[string]any{
			{"name": "tone", "baseline": 0.50, "candidate": 0.51},
		},
		"retention_probes": []map[string]any{
			{"name": "math", "baseline": 0.90, "candidate": 0.70},
		},
	})
	if w.Code != http.StatusOK {
		t.Fatalf("assess fail status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var c1Failed sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c1Failed); err != nil {
		t.Fatalf("unmarshal failed assess: %v", err)
	}
	if c1Failed.Status != sleepsteer.StatusFailed || c1Failed.Assessment == nil || c1Failed.Assessment.Passed {
		t.Fatalf("expected failed assessment, got %+v", c1Failed)
	}

	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/activate", map[string]any{})
	if w.Code != http.StatusPreconditionFailed {
		t.Fatalf("activate failed cycle status = %d, want 412; body=%s", w.Code, w.Body.String())
	}

	// Assess passing -> 200 OK with status=assessed.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/assess", map[string]any{
		"target_probes": []map[string]any{
			{"name": "tone", "baseline": 0.40, "candidate": 0.75, "held_out": true},
		},
		"retention_probes": []map[string]any{
			{"name": "math", "baseline": 0.90, "candidate": 0.89},
		},
	})
	if w.Code != http.StatusOK {
		t.Fatalf("assess pass status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var c1Passed sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c1Passed); err != nil {
		t.Fatalf("unmarshal passed assess: %v", err)
	}
	if c1Passed.Status != sleepsteer.StatusAssessed || c1Passed.Assessment == nil || !c1Passed.Assessment.Passed {
		t.Fatalf("expected passed assessment, got %+v", c1Passed)
	}

	// Activate passing cycle (empty body allowed) -> 200 OK.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/activate", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("activate cycle 1 status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var prof1 sleepsteer.ActiveProfile
	if err := json.Unmarshal(w.Body.Bytes(), &prof1); err != nil {
		t.Fatalf("unmarshal active profile 1: %v", err)
	}
	if prof1.ActiveCycleID != c1.CycleID || prof1.Forced {
		t.Fatalf("unexpected active profile 1: %+v", prof1)
	}

	// Create cycle 2 for another model (for list filter tests) and force-activate it.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", map[string]any{
		"model_name":  "llama3.2:3b",
		"blob_digest": "sha256:bbb222",
		"neurons": []map[string]any{
			{"layer": 4, "n": 120, "raw": -0.25, "mode": "add"},
		},
	})
	if w.Code != http.StatusCreated {
		t.Fatalf("create cycle 2 status = %d, want 201; body=%s", w.Code, w.Body.String())
	}
	var c2 sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c2); err != nil {
		t.Fatalf("unmarshal cycle 2: %v", err)
	}

	// List cycles with model & status filters.
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/cycles?model=QWEN3", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("list filter model status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var listResp sleepSteerListCyclesResponse
	if err := json.Unmarshal(w.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("unmarshal list: %v", err)
	}
	if len(listResp.Cycles) != 1 || listResp.Cycles[0].CycleID != c1.CycleID {
		t.Fatalf("model filter expected only c1, got %+v", listResp.Cycles)
	}

	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/cycles?status=candidate", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("list filter status status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	if err := json.Unmarshal(w.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("unmarshal status list: %v", err)
	}
	if len(listResp.Cycles) != 1 || listResp.Cycles[0].CycleID != c2.CycleID {
		t.Fatalf("status filter expected only c2, got %+v", listResp.Cycles)
	}

	// Force-activate unassessed cycle 2 -> 200 OK.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c2.CycleID+"/activate", map[string]any{
		"force": true,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("force activate c2 status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var prof2 sleepsteer.ActiveProfile
	if err := json.Unmarshal(w.Body.Bytes(), &prof2); err != nil {
		t.Fatalf("unmarshal prof2: %v", err)
	}
	if prof2.ActiveCycleID != c2.CycleID || !prof2.Forced || len(prof2.PreviousCycleIDs) != 1 || prof2.PreviousCycleIDs[0] != c1.CycleID {
		t.Fatalf("unexpected prof2: %+v", prof2)
	}

	// Inspect active with and without ?namespace=default.
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active?namespace=default", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("active?namespace=default status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var activeNSResp sleepSteerActiveByNamespaceResponse
	if err := json.Unmarshal(w.Body.Bytes(), &activeNSResp); err != nil {
		t.Fatalf("unmarshal activeNSResp: %v", err)
	}
	if activeNSResp.Active == nil || activeNSResp.Active.ActiveCycleID != c2.CycleID || len(activeNSResp.Profiles) != 1 {
		t.Fatalf("unexpected activeNSResp: %+v", activeNSResp)
	}

	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("active (all) status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var activeAllResp sleepSteerListActiveResponse
	if err := json.Unmarshal(w.Body.Bytes(), &activeAllResp); err != nil {
		t.Fatalf("unmarshal activeAllResp: %v", err)
	}
	if len(activeAllResp.Profiles) != 1 || activeAllResp.Profiles[0].ActiveCycleID != c2.CycleID {
		t.Fatalf("unexpected activeAllResp: %+v", activeAllResp)
	}

	// Rollback restores c1 -> 200 OK.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/rollback", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("rollback 1 status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var rb1 sleepsteer.ActiveProfile
	if err := json.Unmarshal(w.Body.Bytes(), &rb1); err != nil {
		t.Fatalf("unmarshal rb1: %v", err)
	}
	if rb1.ActiveCycleID != c1.CycleID {
		t.Fatalf("rollback 1 active_cycle_id = %q, want %q", rb1.ActiveCycleID, c1.CycleID)
	}

	// Second rollback clears active profile -> 200 OK.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/rollback", map[string]any{})
	if w.Code != http.StatusOK {
		t.Fatalf("rollback 2 status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var rb2 sleepsteer.ActiveProfile
	if err := json.Unmarshal(w.Body.Bytes(), &rb2); err != nil {
		t.Fatalf("unmarshal rb2: %v", err)
	}
	if rb2.ActiveCycleID != "" {
		t.Fatalf("expected cleared active_cycle_id after second rollback, got %q", rb2.ActiveCycleID)
	}

	// Third rollback when nothing is active -> 409 Conflict.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/rollback", nil)
	if w.Code != http.StatusConflict {
		t.Fatalf("rollback when empty status = %d, want 409; body=%s", w.Code, w.Body.String())
	}

	// Re-activate c1, then reset fast memory -> 200 OK and active cleared.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c1.CycleID+"/activate", map[string]any{
		"force": true,
	})
	if w.Code != http.StatusOK {
		t.Fatalf("re-activate c1 status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/reset", map[string]any{
		"reason": "graduated to LoRA",
	})
	if w.Code != http.StatusOK {
		t.Fatalf("reset status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	var resetProf sleepsteer.ActiveProfile
	if err := json.Unmarshal(w.Body.Bytes(), &resetProf); err != nil {
		t.Fatalf("unmarshal resetProf: %v", err)
	}
	if resetProf.ActiveCycleID != "" || resetProf.ResetReason != "graduated to LoRA" {
		t.Fatalf("unexpected resetProf: %+v", resetProf)
	}

	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active?namespace=default", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("active after reset status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
	if err := json.Unmarshal(w.Body.Bytes(), &activeNSResp); err != nil {
		t.Fatalf("unmarshal active after reset: %v", err)
	}
	if activeNSResp.Active != nil || len(activeNSResp.Profiles) != 0 {
		t.Fatalf("expected active cleared after reset, got %+v", activeNSResp)
	}

	// Invalid namespace -> 400 Bad Request across endpoints.
	for _, tc := range []struct {
		method string
		path   string
		body   any
	}{
		{http.MethodGet, "/api/sleep/steer/cycles?namespace=../escape", nil},
		{http.MethodGet, "/api/sleep/steer/cycles/" + c1.CycleID + "?namespace=bad/ns", nil},
		{http.MethodGet, "/api/sleep/steer/active?namespace=bad%20ns", nil},
		{http.MethodPost, "/api/sleep/steer/rollback", map[string]any{"namespace": "../bad"}},
		{http.MethodPost, "/api/sleep/steer/reset", map[string]any{"namespace": "../bad"}},
		{http.MethodPost, "/api/sleep/steer/cycles", map[string]any{
			"namespace":  "../bad",
			"model_name": "qwen3:8b",
			"neurons":    []map[string]any{{"layer": 1, "n": 2, "raw": 0.1}},
		}},
	} {
		w = doSleepSteerJSON(t, r, tc.method, tc.path, tc.body)
		if w.Code != http.StatusBadRequest {
			t.Errorf("%s %s with invalid namespace: status = %d, want 400; body=%s", tc.method, tc.path, w.Code, w.Body.String())
		}
	}
}

func TestSleepSteerNamespaceQueryFallback(t *testing.T) {
	_, r, _ := newTestSleepSteerRouter(t)

	// Create in custom namespace "ops".
	w := doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", map[string]any{
		"namespace":   "ops",
		"model_name":  "qwen3:8b",
		"blob_digest": "sha256:ops111",
		"neurons":     []map[string]any{{"layer": 3, "n": 42, "raw": 0.2}},
	})
	if w.Code != http.StatusCreated {
		t.Fatalf("create in ops status = %d, want 201; body=%s", w.Code, w.Body.String())
	}
	var c sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &c); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	// Assess using ?namespace=ops query fallback.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c.CycleID+"/assess?namespace=ops", map[string]any{
		"target_probes": []map[string]any{{"name": "p1", "baseline": 0.3, "candidate": 0.8}},
	})
	if w.Code != http.StatusOK {
		t.Fatalf("assess with query namespace status = %d, want 200; body=%s", w.Code, w.Body.String())
	}

	// Activate using ?namespace=ops query fallback and empty body.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+c.CycleID+"/activate?namespace=ops", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("activate with query namespace status = %d, want 200; body=%s", w.Code, w.Body.String())
	}

	// Default namespace must remain unaffected.
	w = doSleepSteerJSON(t, r, http.MethodGet, "/api/sleep/steer/active?namespace=default", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("get default active status = %d, want 200", w.Code)
	}
	var defResp sleepSteerActiveByNamespaceResponse
	if err := json.Unmarshal(w.Body.Bytes(), &defResp); err != nil {
		t.Fatalf("unmarshal default active: %v", err)
	}
	if defResp.Active != nil {
		t.Fatalf("expected default namespace inactive, got %+v", defResp.Active)
	}

	// Rollback via ?namespace=ops query fallback.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/rollback?namespace=ops", nil)
	if w.Code != http.StatusOK {
		t.Fatalf("rollback ops status = %d, want 200; body=%s", w.Code, w.Body.String())
	}
}

func TestSleepSteerModelOptionsInjection(t *testing.T) {
	s, _, store := newTestSleepSteerRouter(t)

	activateCycle := func(ns, modelName, digest string, neurons []api.NeuronPushRequest) {
		t.Helper()
		cyc, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
			Namespace:  ns,
			ModelName:  modelName,
			BlobDigest: digest,
			Neurons:    neurons,
		})
		if err != nil {
			t.Fatalf("CreateCycle(%s): %v", ns, err)
		}
		if _, err := store.Activate(ns, cyc.CycleID, true); err != nil {
			t.Fatalf("Activate(%s): %v", ns, err)
		}
	}

	activateCycle("default", "qwen3:8b", "sha256:gooddigest", []api.NeuronPushRequest{
		{Layer: sleepSteerIntPtr(9), N: sleepSteerIntPtr(7601), Raw: sleepSteerFloat32Ptr(0.35), Mode: api.NeuronModeAdd},
	})
	activateCycle("ops-concise", "qwen3:8b", "sha256:gooddigest", []api.NeuronPushRequest{
		{Layer: sleepSteerIntPtr(10), N: sleepSteerIntPtr(1234), Raw: sleepSteerFloat32Ptr(-0.5), Mode: api.NeuronModeAdd},
	})

	matchingModel := &Model{
		Name:             "registry.ollama.ai/library/qwen3:8b",
		ShortName:        "qwen3:8b",
		WeightBlobDigest: "sha256:gooddigest",
	}

	// 1. Active profile injected automatically when model & blob_digest match.
	opts, err := s.modelOptions(matchingModel, nil)
	if err != nil {
		t.Fatalf("modelOptions matching model: %v", err)
	}
	if len(opts.Neurons) != 1 || *opts.Neurons[0].Layer != 9 || *opts.Neurons[0].N != 7601 {
		t.Fatalf("expected default active neuron L9.N7601 injected, got %+v", opts.Neurons)
	}

	// 2. Mismatched blob_digest fails closed (NOT injected).
	driftedModel := &Model{
		Name:             "qwen3:8b",
		ShortName:        "qwen3:8b",
		WeightBlobDigest: "sha256:drifteddigest",
	}
	opts, err = s.modelOptions(driftedModel, nil)
	if err != nil {
		t.Fatalf("modelOptions drifted model: %v", err)
	}
	if len(opts.Neurons) != 0 {
		t.Fatalf("expected fail-closed (0 neurons) on digest mismatch, got %+v", opts.Neurons)
	}

	// 3. User options.neurons merged with active profile (active prepended, user appended).
	opts, err = s.modelOptions(matchingModel, map[string]any{
		"neurons": []any{
			map[string]any{"layer": float64(11), "n": float64(42), "raw": float64(0.2), "mode": "add"},
		},
	})
	if err != nil {
		t.Fatalf("modelOptions merge user neurons: %v", err)
	}
	if len(opts.Neurons) != 2 || *opts.Neurons[0].Layer != 9 || *opts.Neurons[1].Layer != 11 {
		t.Fatalf("expected merged [L9, L11], got %+v", opts.Neurons)
	}

	// 4. User options.neurons overflow (> api.MaxNeuronPushes = 8) returns error.
	var eightUser []any
	for i := 0; i < api.MaxNeuronPushes; i++ {
		eightUser = append(eightUser, map[string]any{
			"layer": float64(20 + i),
			"n":     float64(100 + i),
			"raw":   float64(0.1),
			"mode":  "add",
		})
	}
	_, err = s.modelOptions(matchingModel, map[string]any{
		"neurons": eightUser,
	})
	if !errors.Is(err, sleepsteer.ErrNeuronLimitExceeded) {
		t.Fatalf("expected ErrNeuronLimitExceeded on 1+8 merge, got %v", err)
	}

	// 4b. Overriding the active channel with 8 total user pushes succeeds (active entry dropped).
	overrideEight := append([]any{
		map[string]any{"layer": float64(9), "n": float64(7601), "raw": float64(0.99), "mode": "add"},
	}, eightUser[:7]...)
	opts, err = s.modelOptions(matchingModel, map[string]any{
		"neurons": overrideEight,
	})
	if err != nil {
		t.Fatalf("expected override merge to succeed at cap 8, got %v", err)
	}
	if len(opts.Neurons) != api.MaxNeuronPushes {
		t.Fatalf("expected %d neurons after override merge, got %d", api.MaxNeuronPushes, len(opts.Neurons))
	}

	// 5. sleep_steer_disable: true bypasses active injection while preserving explicit user options.neurons.
	for _, tc := range []struct {
		name string
		opts map[string]any
	}{
		{
			name: "top-level disable",
			opts: map[string]any{
				"sleep_steer_disable": true,
				"neurons": []any{
					map[string]any{"layer": float64(12), "n": float64(55), "raw": float64(0.4), "mode": "add"},
				},
			},
		},
		{
			name: "nested zerollama disable",
			opts: map[string]any{
				"zerollama": map[string]any{
					"sleep_steer_disable": true,
				},
				"neurons": []any{
					map[string]any{"layer": float64(12), "n": float64(55), "raw": float64(0.4), "mode": "add"},
				},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := s.modelOptions(matchingModel, tc.opts)
			if err != nil {
				t.Fatalf("modelOptions(%s): %v", tc.name, err)
			}
			if len(got.Neurons) != 1 || *got.Neurons[0].Layer != 12 || *got.Neurons[0].N != 55 {
				t.Fatalf("expected only explicit user neuron L12.N55, got %+v", got.Neurons)
			}
		})
	}

	// 6. Custom sleep_namespace (top-level and nested zerollama) isolates namespaces cleanly.
	opts, err = s.modelOptions(matchingModel, map[string]any{
		"sleep_namespace": "ops-concise",
	})
	if err != nil {
		t.Fatalf("modelOptions top-level sleep_namespace: %v", err)
	}
	if len(opts.Neurons) != 1 || *opts.Neurons[0].Layer != 10 || *opts.Neurons[0].N != 1234 {
		t.Fatalf("expected ops-concise neuron L10.N1234, got %+v", opts.Neurons)
	}

	opts, err = s.modelOptions(matchingModel, map[string]any{
		"zerollama": map[string]any{
			"sleep_namespace": "ops-concise",
		},
	})
	if err != nil {
		t.Fatalf("modelOptions nested zerollama.sleep_namespace: %v", err)
	}
	if len(opts.Neurons) != 1 || *opts.Neurons[0].Layer != 10 || *opts.Neurons[0].N != 1234 {
		t.Fatalf("expected nested ops-concise neuron L10.N1234, got %+v", opts.Neurons)
	}

	// Unpopulated namespace yields 0 neurons (isolated from default & ops-concise).
	opts, err = s.modelOptions(matchingModel, map[string]any{
		"sleep_namespace": "empty-ns",
	})
	if err != nil {
		t.Fatalf("modelOptions empty namespace: %v", err)
	}
	if len(opts.Neurons) != 0 {
		t.Fatalf("expected 0 neurons in empty-ns, got %+v", opts.Neurons)
	}

	// ShortName lookup when digest is empty and Name is fully qualified.
	noDigestModel := &Model{
		Name:      "registry.ollama.ai/library/qwen3:8b",
		ShortName: "qwen3:8b",
	}
	opts, err = s.modelOptions(noDigestModel, nil)
	if err != nil {
		t.Fatalf("modelOptions ShortName fallback: %v", err)
	}
	if len(opts.Neurons) != 1 || *opts.Neurons[0].Layer != 9 {
		t.Fatalf("expected ShortName fallback to match default active L9, got %+v", opts.Neurons)
	}
}

func TestSleepSteerLazyStoreInitialization(t *testing.T) {
	modelsDir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", modelsDir)

	s := &Server{}
	store1, err := s.sleepSteerStore()
	if err != nil {
		t.Fatalf("sleepSteerStore first call: %v", err)
	}
	store2, err := s.sleepSteerStore()
	if err != nil {
		t.Fatalf("sleepSteerStore second call: %v", err)
	}
	if store1 == nil || store1 != store2 {
		t.Fatalf("expected cached singleton store, got %p vs %p", store1, store2)
	}
	if _, _, err := store1.CreateCycle(sleepsteer.CreateCycleRequest{
		ModelName: "qwen3:8b",
		Neurons:   []api.NeuronPushRequest{{Layer: sleepSteerIntPtr(1), N: sleepSteerIntPtr(2), Raw: sleepSteerFloat32Ptr(0.1)}},
	}); err != nil {
		t.Fatalf("CreateCycle on lazy store: %v", err)
	}
	_ = fmt.Sprintf("verified lazy store under %s", modelsDir)
}

func TestSleepSteerModelOptionsResolvesGGUFNeurons(t *testing.T) {
	s, _, store := newTestSleepSteerRouter(t)

	ggufPath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "llama",
		"general.alignment":         uint32(32),
		"llama.block_count":         uint32(1),
		"llama.expert_count":        uint32(0),
		"llama.embedding_length":    uint32(4),
		"llama.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})

	cyc, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		ModelName:  "tiny-llama:latest",
		BlobDigest: "sha256:ggufdigest",
		Neurons: []api.NeuronPushRequest{
			{Layer: sleepSteerIntPtr(0), N: sleepSteerIntPtr(3), Raw: sleepSteerFloat32Ptr(0.25), Mode: api.NeuronModeAdd},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle: %v", err)
	}
	if _, err := store.Activate("default", cyc.CycleID, true); err != nil {
		t.Fatalf("Activate: %v", err)
	}

	m := &Model{
		Name:             "tiny-llama:latest",
		ShortName:        "tiny-llama:latest",
		ModelPath:        ggufPath,
		WeightBlobDigest: "sha256:ggufdigest",
	}
	opts, err := s.modelOptions(m, nil)
	if err != nil {
		t.Fatalf("modelOptions with GGUF: %v", err)
	}
	if len(opts.ResolvedNeurons) != 1 || opts.ResolvedNeurons[0].Layer != 0 || opts.ResolvedNeurons[0].N != 3 {
		t.Fatalf("expected resolved neuron L0.N3, got %+v", opts.ResolvedNeurons)
	}
}

func TestSleepSteerEnrichmentAndActivateDigestMismatch(t *testing.T) {
	_, r, _ := newTestSleepSteerRouter(t)

	ggufPath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "llama",
		"general.alignment":         uint32(32),
		"llama.block_count":         uint32(2),
		"llama.expert_count":        uint32(0),
		"llama.embedding_length":    uint32(4),
		"llama.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 8, 4),
		f32Tensor("blk.1.ffn_down.weight", 8, 4),
	})

	ggufFile, err := os.Open(ggufPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	modelLayer, err := manifest.NewLayer(ggufFile, "application/vnd.ollama.image.model")
	ggufFile.Close()
	if err != nil {
		t.Fatalf("NewLayer(model): %v", err)
	}
	cfgData, err := json.Marshal(model.ConfigV2{
		ModelFormat: "gguf",
		ModelFamily: "llama",
	})
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	cfgLayer, err := manifest.NewLayer(bytes.NewReader(cfgData), "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatalf("NewLayer(config): %v", err)
	}
	if err := manifest.WriteManifest(model.ParseName("local-llama:latest"), cfgLayer, []manifest.Layer{modelLayer}); err != nil {
		t.Fatalf("WriteManifest: %v", err)
	}

	// 1. Create without blob_digest or fingerprint -> enriched from local GGUF model.
	w := doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", map[string]any{
		"model_name": "local-llama:latest",
		"neurons":    []map[string]any{{"layer": 0, "n": 2, "raw": 0.2}},
	})
	if w.Code != http.StatusCreated {
		t.Fatalf("create enriched cycle status = %d, want 201; body=%s", w.Code, w.Body.String())
	}
	var enriched sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &enriched); err != nil {
		t.Fatalf("unmarshal enriched: %v", err)
	}
	if enriched.BlobDigest != modelLayer.Digest {
		t.Fatalf("enriched blob_digest = %q, want %q", enriched.BlobDigest, modelLayer.Digest)
	}
	if enriched.Fingerprint.Architecture != "llama" || enriched.Fingerprint.BlockCount != 2 || enriched.Fingerprint.FeedForwardLength != 8 {
		t.Fatalf("unexpected enriched fingerprint: %+v", enriched.Fingerprint)
	}

	// 2. Create with a stale/different blob_digest -> activate must reject with 409 Conflict.
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles", map[string]any{
		"model_name":  "local-llama:latest",
		"blob_digest": "sha256:stale-different-digest",
		"neurons":     []map[string]any{{"layer": 0, "n": 2, "raw": 0.2}},
	})
	if w.Code != http.StatusCreated {
		t.Fatalf("create stale cycle status = %d, want 201; body=%s", w.Code, w.Body.String())
	}
	var stale sleepsteer.Cycle
	if err := json.Unmarshal(w.Body.Bytes(), &stale); err != nil {
		t.Fatalf("unmarshal stale: %v", err)
	}
	w = doSleepSteerJSON(t, r, http.MethodPost, "/api/sleep/steer/cycles/"+stale.CycleID+"/activate", map[string]any{
		"force": true,
	})
	if w.Code != http.StatusConflict {
		t.Fatalf("activate with mismatched blob_digest status = %d, want 409; body=%s", w.Code, w.Body.String())
	}
}

func TestSleepSteerSlowPromotionResetBridge(t *testing.T) {
	// Verify sleep/<ns> namespace extraction and default option propagation.
	for _, tc := range []struct {
		ref  string
		want string
	}{
		{"sleep/ops", "ops"},
		{"  sleep/ops_1-2  ", "ops_1-2"},
		{"sleep/", ""},
		{"sleep/../bad", ""},
		{"sleep/ops:latest", ""},
		{"sleep-11111111-2222-3333-4444-555555555555:latest", ""},
		{"qwen3:8b", ""},
	} {
		if got := sleepNamespaceFromModelRef(tc.ref); got != tc.want {
			t.Fatalf("sleepNamespaceFromModelRef(%q) = %q, want %q", tc.ref, got, tc.want)
		}
	}
	defaulted := withDefaultSleepNamespace(nil, "ops")
	if defaulted["sleep_namespace"] != "ops" {
		t.Fatalf("withDefaultSleepNamespace(nil, ops) = %+v", defaulted)
	}
	preserved := withDefaultSleepNamespace(map[string]any{"sleep_namespace": "custom"}, "ops")
	if preserved["sleep_namespace"] != "custom" {
		t.Fatalf("withDefaultSleepNamespace overwrote explicit namespace: %+v", preserved)
	}

	modelsDir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", modelsDir)

	s := &Server{}
	store, err := s.sleepSteerStore()
	if err != nil {
		t.Fatalf("sleepSteerStore: %v", err)
	}

	// Activate a fast-memory steering cycle in namespace "ops".
	cyc, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		Namespace:  "ops",
		ModelName:  "qwen3:8b",
		BlobDigest: "sha256:base-weights-v1",
		Neurons: []api.NeuronPushRequest{
			{Layer: sleepSteerIntPtr(9), N: sleepSteerIntPtr(7601), Raw: sleepSteerFloat32Ptr(0.35), Mode: api.NeuronModeAdd},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle: %v", err)
	}
	if _, err := store.Activate("ops", cyc.CycleID, true); err != nil {
		t.Fatalf("Activate: %v", err)
	}

	activePath := filepath.Join(modelsDir, "sleep-steer", "ops", "active.json")
	if _, err := os.Stat(activePath); err != nil {
		t.Fatalf("expected active.json at %s: %v", activePath, err)
	}

	baseModel := &Model{
		Name:             "registry.ollama.ai/library/qwen3:8b",
		ShortName:        "qwen3:8b",
		WeightBlobDigest: "sha256:base-weights-v1",
	}

	// Sanity check: active fast-memory steering injects before slow-memory promotion.
	opts, err := s.modelOptions(baseModel, map[string]any{"sleep_namespace": "ops"})
	if err != nil {
		t.Fatalf("modelOptions before promotion: %v", err)
	}
	if len(opts.Neurons) != 1 || *opts.Neurons[0].Layer != 9 || *opts.Neurons[0].N != 7601 {
		t.Fatalf("expected L9.N7601 before promotion, got %+v", opts.Neurons)
	}

	// Strict blob_digest guard: a newly promoted slow-memory checkpoint NEVER
	// inherits stale fast-memory steering vectors from an older weight digest,
	// nor when its weight digest is missing.
	promotedModel := &Model{
		Name:             "registry.ollama.ai/library/sleep-11111111-2222-3333-4444-555555555555:latest",
		ShortName:        "sleep-11111111-2222-3333-4444-555555555555:latest",
		WeightBlobDigest: "sha256:promoted-weights-v2",
	}
	opts, err = s.modelOptions(promotedModel, map[string]any{"sleep_namespace": "ops"})
	if err != nil {
		t.Fatalf("modelOptions promoted model: %v", err)
	}
	if len(opts.Neurons) != 0 {
		t.Fatalf("promoted slow-memory checkpoint inherited stale steering: %+v", opts.Neurons)
	}
	promotedNoDigest := &Model{
		Name:      "sleep/ops",
		ShortName: "sleep/ops",
	}
	opts, err = s.modelOptions(promotedNoDigest, nil)
	if err != nil {
		t.Fatalf("modelOptions promoted no-digest model: %v", err)
	}
	if len(opts.Neurons) != 0 {
		t.Fatalf("slow-memory model without digest must fail closed, got %+v", opts.Neurons)
	}

	// Simulate slow-memory promotion writing the reset JSON to active.json.
	resetPayload := map[string]any{
		"namespace":          "ops",
		"active_cycle_id":    "",
		"neurons":            []any{},
		"previous_cycle_ids": []string{cyc.CycleID},
		"reset_reason":       "slow-memory sleep promotion of cycle 11111111-2222-3333-4444-555555555555",
	}
	rawReset, err := json.MarshalIndent(resetPayload, "", "  ")
	if err != nil {
		t.Fatalf("marshal reset payload: %v", err)
	}
	if err := os.WriteFile(activePath, rawReset, 0o644); err != nil {
		t.Fatalf("write reset active.json: %v", err)
	}

	// Store and modelOptions must immediately reflect the cleared fast-memory profile.
	gotActive, err := store.GetActive("ops")
	if err != nil || gotActive != nil {
		t.Fatalf("GetActive(ops) after slow promotion reset = (%+v, %v), want (nil, nil)", gotActive, err)
	}
	gotForModel, err := store.ActiveForModel("ops", "qwen3:8b", "sha256:base-weights-v1")
	if err != nil || gotForModel != nil {
		t.Fatalf("ActiveForModel(ops) after slow promotion reset = (%+v, %v), want (nil, nil)", gotForModel, err)
	}
	opts, err = s.modelOptions(baseModel, map[string]any{"sleep_namespace": "ops"})
	if err != nil {
		t.Fatalf("modelOptions after slow promotion reset: %v", err)
	}
	if len(opts.Neurons) != 0 {
		t.Fatalf("expected 0 neurons after slow promotion reset, got %+v", opts.Neurons)
	}

	// Reset profile preserves previous_cycle_ids and reset_reason on disk; Rollback
	// reports ErrNothingToRollback while cleared, and the preserved prior cycle
	// remains inspectable and re-activatable if an operator wants to restore it.
	rawDisk, err := os.ReadFile(activePath)
	if err != nil {
		t.Fatalf("read active.json: %v", err)
	}
	var diskProfile sleepsteer.ActiveProfile
	if err := json.Unmarshal(rawDisk, &diskProfile); err != nil {
		t.Fatalf("unmarshal active.json: %v", err)
	}
	if len(diskProfile.PreviousCycleIDs) != 1 || diskProfile.PreviousCycleIDs[0] != cyc.CycleID {
		t.Fatalf("expected preserved previous_cycle_ids=[%s], got %+v", cyc.CycleID, diskProfile.PreviousCycleIDs)
	}
	if diskProfile.ResetReason == "" {
		t.Fatalf("expected non-empty reset_reason on disk")
	}
	if _, err := store.Rollback("ops"); !errors.Is(err, sleepsteer.ErrNothingToRollback) {
		t.Fatalf("Rollback(ops) after reset = %v, want ErrNothingToRollback", err)
	}
	prior, err := store.GetCycle("ops", cyc.CycleID)
	if err != nil || prior.CycleID != cyc.CycleID {
		t.Fatalf("prior cycle lost after reset: (%+v, %v)", prior, err)
	}
	if restored, err := store.Activate("ops", cyc.CycleID, true); err != nil || restored.ActiveCycleID != cyc.CycleID {
		t.Fatalf("re-activating preserved prior cycle failed: (%+v, %v)", restored, err)
	}
}
