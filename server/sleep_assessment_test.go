package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/ollama/ollama/x/trainingworker"
)

func assessmentFixture(t *testing.T, root string) (*sleepCycleStore, *sleepCycle, map[string]any) {
	t.Helper()
	st, err := newSleepCycleStore(root)
	if err != nil {
		t.Fatal(err)
	}
	c := &sleepCycle{ID: uuid.NewString(), Request: sleepTestRequest(), RequestHash: "input", State: "candidate"}
	outcome := []byte(`{"status":"ok","cycle_id":"` + c.ID + `","adapter_digest":"adapter","gguf_digest":"gguf"}`)
	c.Result = outcome
	if err = st.save(c); err != nil {
		t.Fatal(err)
	}
	dir := st.dir(c.Request.Namespace, c.ID)
	if err = os.WriteFile(filepath.Join(dir, "outcome.json"), outcome, 0600); err != nil {
		t.Fatal(err)
	}
	hash := sha256.Sum256(outcome)
	evidence := map[string]any{"version": 1, "cycle_id": c.ID, "namespace": c.Request.Namespace,
		"request_hash": c.RequestHash, "outcome_sha256": hex.EncodeToString(hash[:]),
		"adapter_digest": "adapter", "gguf_digest": "gguf", "fixture_hash": "fixture",
		"status": "passed", "activation": "not_activated", "gate": map[string]any{"passed": true, "fixture_hash": "fixture"}}
	writeAssessmentFixture(t, dir, evidence)
	return st, c, evidence
}
func writeAssessmentFixture(t *testing.T, dir string, evidence map[string]any) {
	t.Helper()
	raw, err := json.Marshal(evidence)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, "assessment.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
}
func TestSleepAssessmentBindingsAndStaleEvidence(t *testing.T) {
	st, c, evidence := assessmentFixture(t, t.TempDir())
	dir := st.dir(c.Request.Namespace, c.ID)
	result := readSleepAssessment(dir, c)
	if result.Status != "passed" || result.Activation != "not_activated" || !result.ArtifactRecheckRequired {
		t.Fatalf("%+v", result)
	}
	evidence["request_hash"] = "changed"
	writeAssessmentFixture(t, dir, evidence)
	if got := readSleepAssessment(dir, c); got.Status != "stale" {
		t.Fatalf("%+v", got)
	}
	evidence["request_hash"] = c.RequestHash
	evidence["status"] = "rejected"
	writeAssessmentFixture(t, dir, evidence)
	if got := readSleepAssessment(dir, c); got.Status != "invalid" {
		t.Fatalf("%+v", got)
	}
	evidence["gate"] = map[string]any{"passed": false, "fixture_hash": "fixture"}
	writeAssessmentFixture(t, dir, evidence)
	if got := readSleepAssessment(dir, c); got.Status != "rejected" {
		t.Fatalf("%+v", got)
	}
	if err := os.WriteFile(filepath.Join(dir, "outcome.json"), []byte(`{}`), 0600); err != nil {
		t.Fatal(err)
	}
	if got := readSleepAssessment(dir, c); got.Status != "stale" {
		t.Fatalf("%+v", got)
	}
}
func TestSleepAssessmentHTTPStatusSurvivesRestartWithoutActivating(t *testing.T) {
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	_, c, _ := assessmentFixture(t, filepath.Join(root, "sleep"))
	gin.SetMode(gin.TestMode)
	s := &Server{training: &trainingworker.Client{}}
	router := gin.New()
	s.registerTrainingRoutes(router)
	req := httptest.NewRequest(http.MethodGet, "/api/sleep/cycles/"+c.ID+"?namespace=lab", nil)
	w := httptest.NewRecorder()
	router.ServeHTTP(w, req)
	if w.Code != 200 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	var body struct {
		State      string                 `json:"state"`
		Assessment sleepAssessmentSummary `json:"assessment"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body.State != "candidate" || body.Assessment.Status != "passed" {
		t.Fatalf("%s", w.Body.String())
	}
}
