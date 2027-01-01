package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/sleepsteer"
)

func TestNeuronAndAtlasRoutesMountedInGenerateRoutes(t *testing.T) {
	gin.SetMode(gin.TestMode)
	home := t.TempDir()
	t.Setenv("OLLAMA_MODELS", filepath.Join(home, "models"))
	setTestHome(t, home)

	s := &Server{}
	h, err := s.GenerateRoutes(nil)
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}
	ts := httptest.NewServer(h)
	defer ts.Close()

	// 1. GET /api/neurons
	t.Run("GET /api/neurons", func(t *testing.T) {
		resp, err := ts.Client().Get(ts.URL + "/api/neurons")
		if err != nil {
			t.Fatalf("GET /api/neurons: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var body struct {
			Models []string `json:"models"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
			t.Fatalf("decode: %v", err)
		}
	})

	// 2. GET /api/neurons/qwen3-8b/search?q=
	t.Run("GET /api/neurons/qwen3-8b/search", func(t *testing.T) {
		resp, err := ts.Client().Get(ts.URL + "/api/neurons/qwen3-8b/search?q=")
		if err != nil {
			t.Fatalf("GET /api/neurons/qwen3-8b/search: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var body struct {
			Model   string           `json:"model"`
			Q       string           `json:"q"`
			Neurons []map[string]any `json:"neurons"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if body.Model != "qwen3-8b" {
			t.Fatalf("model = %q, want qwen3-8b", body.Model)
		}
	})

	// 3. GET /api/neurons/qwen3-8b/L9/n7601 (200 if in built-in catalog, else 404 JSON)
	t.Run("GET /api/neurons/qwen3-8b/L9/n7601", func(t *testing.T) {
		resp, err := ts.Client().Get(ts.URL + "/api/neurons/qwen3-8b/L9/n7601")
		if err != nil {
			t.Fatalf("GET /api/neurons/qwen3-8b/L9/n7601: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status = %d, want 200 or 404", resp.StatusCode)
		}
		var payload map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatalf("decode JSON: %v", err)
		}
		if resp.StatusCode == http.StatusOK {
			if payload["id"] != "L9.N7601" {
				t.Fatalf("id = %v, want L9.N7601", payload["id"])
			}
		} else if _, ok := payload["error"]; !ok {
			t.Fatalf("expected error field on 404, got %v", payload)
		}
	})

	// 4. GET /api/neurons/qwen3-8b/bad/extra/path -> 404 JSON
	t.Run("GET /api/neurons/qwen3-8b/bad/extra/path", func(t *testing.T) {
		resp, err := ts.Client().Get(ts.URL + "/api/neurons/qwen3-8b/bad/extra/path")
		if err != nil {
			t.Fatalf("GET extra path: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status = %d, want 404", resp.StatusCode)
		}
		var payload map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatalf("decode JSON: %v", err)
		}
		if _, ok := payload["error"]; !ok {
			t.Fatalf("expected error field on 404, got %v", payload)
		}
	})

	// 5. GET /api/atlas/missing-model -> 404 JSON
	t.Run("GET /api/atlas/missing-model", func(t *testing.T) {
		resp, err := ts.Client().Get(ts.URL + "/api/atlas/missing-model")
		if err != nil {
			t.Fatalf("GET /api/atlas/missing-model: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("status = %d, want 404", resp.StatusCode)
		}
		var payload map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
			t.Fatalf("decode JSON: %v", err)
		}
		if _, ok := payload["error"]; !ok {
			t.Fatalf("expected error field on 404, got %v", payload)
		}
	})
}

func TestStatusAndMetricsSleepSteerObservability(t *testing.T) {
	gin.SetMode(gin.TestMode)
	home := t.TempDir()
	t.Setenv("OLLAMA_MODELS", filepath.Join(home, "models"))
	setTestHome(t, home)

	store, err := sleepsteer.NewStore(filepath.Join(home, "sleep-steer"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	s := &Server{sleepSteer: store}
	h, err := s.GenerateRoutes(nil)
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}
	ts := httptest.NewServer(h)
	defer ts.Close()

	// Empty state: /api/status omits sleep_steer, /api/metrics reports 0 active profiles.
	{
		resp, err := ts.Client().Get(ts.URL + "/api/status")
		if err != nil {
			t.Fatalf("GET /api/status: %v", err)
		}
		var raw map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
			t.Fatalf("decode status: %v", err)
		}
		resp.Body.Close()
		if _, exists := raw["sleep_steer"]; exists {
			t.Fatalf("expected sleep_steer omitted when empty, got %v", raw["sleep_steer"])
		}

		mresp, err := ts.Client().Get(ts.URL + "/api/metrics")
		if err != nil {
			t.Fatalf("GET /api/metrics: %v", err)
		}
		mbodyBytes := make([]byte, 0, 4096)
		buf := make([]byte, 1024)
		for {
			n, rerr := mresp.Body.Read(buf)
			if n > 0 {
				mbodyBytes = append(mbodyBytes, buf[:n]...)
			}
			if rerr != nil {
				break
			}
		}
		mresp.Body.Close()
		mbody := string(mbodyBytes)
		if !strings.Contains(mbody, "zerollama_sleep_steer_active_profiles 0\n") {
			t.Fatalf("expected 0 active profiles in metrics, got:\n%s", mbody)
		}
		if strings.Contains(mbody, "zerollama_sleep_steer_namespace_pushes{") {
			t.Fatalf("unexpected namespace_pushes sample when empty:\n%s", mbody)
		}
		assertPrometheusTextFormat(t, mbody)
	}

	// Create and activate two namespaces ("zeta" with 2 cycles so rollback_depth=1, "alpha" with 1 push),
	// plus a third namespace ("cleared") that is activated then reset so it must be omitted.
	intPtr := func(v int) *int { return &v }
	f32Ptr := func(v float32) *float32 { return &v }

	cycZ1, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		Namespace:  "zeta",
		ModelName:  "qwen3:8b",
		BlobDigest: "sha256:aaa",
		Neurons: []api.NeuronPushRequest{
			{Layer: intPtr(9), N: intPtr(7601), Raw: f32Ptr(1.5)},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle zeta1: %v", err)
	}
	if _, err := store.Activate("zeta", cycZ1.CycleID, true); err != nil {
		t.Fatalf("Activate zeta1: %v", err)
	}
	cycZ2, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		Namespace:     "zeta",
		ParentCycleID: cycZ1.CycleID,
		ModelName:     "qwen3:8b",
		BlobDigest:    "sha256:aaa",
		Neurons: []api.NeuronPushRequest{
			{Layer: intPtr(9), N: intPtr(7601), Raw: f32Ptr(1.5)},
			{Layer: intPtr(10), N: intPtr(4140), Raw: f32Ptr(-0.8)},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle zeta2: %v", err)
	}
	if _, err := store.Activate("zeta", cycZ2.CycleID, true); err != nil {
		t.Fatalf("Activate zeta2: %v", err)
	}

	cycA1, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		Namespace:  "alpha",
		ModelName:  "gemma3:4b",
		BlobDigest: "sha256:bbb",
		Neurons: []api.NeuronPushRequest{
			{Layer: intPtr(5), N: intPtr(100), Raw: f32Ptr(0.5)},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle alpha: %v", err)
	}
	if _, err := store.Activate("alpha", cycA1.CycleID, true); err != nil {
		t.Fatalf("Activate alpha: %v", err)
	}

	cycCleared, _, err := store.CreateCycle(sleepsteer.CreateCycleRequest{
		Namespace: "cleared",
		ModelName: "qwen3:4b",
		Neurons: []api.NeuronPushRequest{
			{Layer: intPtr(1), N: intPtr(2), Raw: f32Ptr(0.3)},
		},
	})
	if err != nil {
		t.Fatalf("CreateCycle cleared: %v", err)
	}
	if _, err := store.Activate("cleared", cycCleared.CycleID, true); err != nil {
		t.Fatalf("Activate cleared: %v", err)
	}
	if _, err := store.ResetFastMemory("cleared", "promoted"); err != nil {
		t.Fatalf("ResetFastMemory cleared: %v", err)
	}

	// Verify GET /api/status returns sorted active namespaces only ("alpha", "zeta").
	resp, err := ts.Client().Get(ts.URL + "/api/status")
	if err != nil {
		t.Fatalf("GET /api/status: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var st api.StatusResponse
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		t.Fatalf("decode StatusResponse: %v", err)
	}
	if len(st.SleepSteer) != 2 {
		t.Fatalf("len(SleepSteer) = %d, want 2 (%+v)", len(st.SleepSteer), st.SleepSteer)
	}
	if st.SleepSteer[0].Namespace != "alpha" || st.SleepSteer[1].Namespace != "zeta" {
		t.Fatalf("order = %q, %q; want alpha, zeta", st.SleepSteer[0].Namespace, st.SleepSteer[1].Namespace)
	}
	if st.SleepSteer[0].ActiveCycleID != cycA1.CycleID || st.SleepSteer[0].NeuronCount != 1 || st.SleepSteer[0].RollbackDepth != 0 {
		t.Fatalf("alpha status = %+v", st.SleepSteer[0])
	}
	if st.SleepSteer[1].ActiveCycleID != cycZ2.CycleID || st.SleepSteer[1].NeuronCount != 2 || st.SleepSteer[1].RollbackDepth != 1 || !st.SleepSteer[1].Forced {
		t.Fatalf("zeta status = %+v", st.SleepSteer[1])
	}
	if st.SleepSteer[1].ActivatedAt.IsZero() {
		t.Fatalf("expected non-zero activated_at on zeta")
	}

	// Verify GET /api/metrics exposes both gauges sorted deterministically.
	w := createRequest(t, s.MetricsHandler, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("metrics status = %d, want 200", w.Code)
	}
	body := w.Body.String()
	wantLines := []string{
		"# TYPE zerollama_sleep_steer_active_profiles gauge",
		"zerollama_sleep_steer_active_profiles 2",
		"# TYPE zerollama_sleep_steer_namespace_pushes gauge",
		`zerollama_sleep_steer_namespace_pushes{namespace="alpha",model="gemma3:4b"} 1`,
		`zerollama_sleep_steer_namespace_pushes{namespace="zeta",model="qwen3:8b"} 2`,
	}
	for _, want := range wantLines {
		if !strings.Contains(body, want) {
			t.Errorf("missing %q in metrics body:\n%s", want, body)
		}
	}
	if strings.Contains(body, `namespace="cleared"`) {
		t.Errorf("reset namespace should not appear in metrics:\n%s", body)
	}
	alphaIdx := strings.Index(body, `zerollama_sleep_steer_namespace_pushes{namespace="alpha"`)
	zetaIdx := strings.Index(body, `zerollama_sleep_steer_namespace_pushes{namespace="zeta"`)
	if alphaIdx < 0 || zetaIdx < 0 || alphaIdx >= zetaIdx {
		t.Errorf("expected alpha before zeta in metrics output (alpha=%d, zeta=%d)", alphaIdx, zetaIdx)
	}
	assertPrometheusTextFormat(t, body)
}
