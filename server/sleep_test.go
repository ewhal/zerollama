package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/ollama/ollama/x/trainingworker"
)

func sleepTestRequest() sleepRequest {
	return sleepRequest{Namespace: "lab", IdempotencyKey: "cycle-one", Approved: true, ModelName: "test/model", Revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Examples: []sleepExample{{SourceID: "a", Prompt: "code?", Response: "blue"}}}
}
func TestSleepValidation(t *testing.T) {
	raw, _ := json.Marshal(sleepTestRequest())
	r, err := decodeSleepRequest(raw)
	if err != nil || r.MaxSteps != 50 || r.MaxLength != 512 {
		t.Fatalf("defaults: %+v %v", r, err)
	}
	for _, change := range []func(*sleepRequest){func(r *sleepRequest) { r.Namespace = "../escape" }, func(r *sleepRequest) { r.Approved = false }, func(r *sleepRequest) { r.Revision = "main" }, func(r *sleepRequest) { r.MaxSteps = 1001 }, func(r *sleepRequest) { r.Examples = nil }} {
		r := sleepTestRequest()
		change(&r)
		raw, _ := json.Marshal(r)
		if _, err := decodeSleepRequest(raw); !errors.Is(err, errTrainingInput) {
			t.Fatalf("accepted %+v", r)
		}
	}
	if _, err := decodeSleepRequest(append(raw[:len(raw)-1], []byte(`,"output_dir":"/tmp/unsafe"}`)...)); err == nil {
		t.Fatal("accepted arbitrary output path")
	}
}
func TestSleepExportQuantValidation(t *testing.T) {
	decode := func(quant string, export bool) (sleepRequest, error) {
		r := sleepTestRequest()
		r.ExportGGUF, r.ExportQuant = export, quant
		raw, _ := json.Marshal(r)
		return decodeSleepRequest(raw)
	}
	omitted, err := decode("", true)
	if err != nil {
		t.Fatal(err)
	}
	explicit, err := decode("q4_k_m", true)
	if err != nil || sleepHash(omitted) != sleepHash(explicit) {
		t.Fatalf("default changed request identity: %v", err)
	}
	for _, quant := range []string{"f16", "q8_0"} {
		r, err := decode(quant, true)
		if err != nil || r.ExportQuant != quant || sleepHash(r) == sleepHash(omitted) {
			t.Fatalf("format not preserved: %+v %v", r, err)
		}
	}
	for _, tc := range []struct {
		quant  string
		export bool
	}{
		{"f16", false}, {"q4_k_m", false}, {"q5_k_m", true}, {"F16", true},
	} {
		if _, err := decode(tc.quant, tc.export); !errors.Is(err, errTrainingInput) {
			t.Fatalf("accepted %+v: %v", tc, err)
		}
	}
}

func TestSleepLearningRateValidation(t *testing.T) {
	r := sleepTestRequest()
	raw, _ := json.Marshal(r)
	defaults, err := decodeSleepRequest(raw)
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []float64{1e-7, 2e-5, 2e-4, 1e-3} {
		r.LearningRate = &value
		raw, _ = json.Marshal(r)
		got, err := decodeSleepRequest(raw)
		if err != nil {
			t.Fatal(err)
		}
		if value == 2e-4 {
			if got.LearningRate != nil || sleepHash(got) != sleepHash(defaults) {
				t.Fatal("default identity changed")
			}
		} else if got.LearningRate == nil || *got.LearningRate != value || sleepHash(got) == sleepHash(defaults) {
			t.Fatal("learning rate not bound to request")
		}
	}
	for _, value := range []float64{0, -1, 1e-8, .01} {
		r.LearningRate = &value
		raw, _ = json.Marshal(r)
		if _, err := decodeSleepRequest(raw); !errors.Is(err, errTrainingInput) {
			t.Fatalf("accepted %g", value)
		}
	}
}

func TestSleepRetentionObjectiveValidation(t *testing.T) {
	r := sleepTestRequest()
	r.Recipe = "on_policy_distill_v1"
	r.RetentionExamples = []sleepExample{{SourceID: "dev", Prompt: "Separate question", Response: "answer"}}
	decode := func(r sleepRequest, extra string) (sleepRequest, error) {
		raw, _ := json.Marshal(r)
		return decodeSleepRequest(append(raw[:len(raw)-1], extra+"}"...))
	}
	legacy, err := decode(r, "")
	if err != nil || sleepHash(legacy) != "a2c67c14bae6d274023531a16722c353f6b43f3aa731d388e91459bd80445bd8" {
		t.Fatalf("legacy request identity changed: %s %v", sleepHash(legacy), err)
	}
	for _, extra := range []string{`,"retention_objective":null`, `,"retention_objective":"unknown"`, `,"retention_weight":1`} {
		if _, err := decode(r, extra); !errors.Is(err, errTrainingInput) {
			t.Fatalf("accepted %s", extra)
		}
	}
	r.RetentionObjective = "parent_kl_v1"
	defaults, err := decode(r, "")
	if err != nil || sleepHash(defaults) == sleepHash(legacy) {
		t.Fatalf("objective missing from identity: %v", err)
	}
	explicit, err := decode(r, `,"retention_weight":1.0`)
	if err != nil || sleepHash(defaults) != sleepHash(explicit) || explicit.RetentionWeight != nil {
		t.Fatalf("default retention weight changed identity: %v", err)
	}
	for _, value := range []string{"0", "-1", "10.01", "1e999", "null", "false", `"1"`} {
		if _, err := decode(r, `,"retention_weight":`+value); !errors.Is(err, errTrainingInput) {
			t.Fatalf("accepted retention_weight %s", value)
		}
	}
	weighted, err := decode(r, `,"retention_weight":10`)
	if err != nil || weighted.RetentionWeight == nil || *weighted.RetentionWeight != 10 || sleepHash(weighted) == sleepHash(defaults) {
		t.Fatalf("weight missing from identity: %v", err)
	}
	r.Recipe = "sft_rehearsal_v1"
	if _, err := decode(r, ""); !errors.Is(err, errTrainingInput) {
		t.Fatal("accepted anchor for rehearsal")
	}
	r.Recipe, r.RetentionExamples = "on_policy_distill_v1", nil
	if _, err := decode(r, ""); !errors.Is(err, errTrainingInput) {
		t.Fatal("accepted anchor without pool")
	}
}

func TestSleepRetentionValidation(t *testing.T) {
	r := sleepTestRequest()
	r.RetentionExamples = []sleepExample{{SourceID: "dev", Prompt: "Separate training question", Response: "answer"}}
	raw, _ := json.Marshal(r)
	got, err := decodeSleepRequest(raw)
	if err != nil || len(got.RetentionExamples) != 1 {
		t.Fatalf("%+v %v", got, err)
	}
	for _, change := range []func(*sleepRequest){
		func(r *sleepRequest) { r.MaxExamples = 2 },
		func(r *sleepRequest) { r.RetentionExamples[0].SourceID = "a" },
		func(r *sleepRequest) { r.RetentionExamples[0].Prompt = "  CODE? " },
		func(r *sleepRequest) { r.RetentionExamples[0].Response = "" },
		func(r *sleepRequest) { r.RetentionExamples = append(r.RetentionExamples, r.RetentionExamples[0]) },
	} {
		invalid := r
		invalid.RetentionExamples = append([]sleepExample{}, r.RetentionExamples...)
		change(&invalid)
		raw, _ = json.Marshal(invalid)
		if _, err := decodeSleepRequest(raw); err == nil {
			t.Fatalf("accepted %+v", invalid)
		}
	}
}

func TestSleepRestartRecoveryAndNamespace(t *testing.T) {
	root := t.TempDir()
	st, err := newSleepCycleStore(root)
	if err != nil {
		t.Fatal(err)
	}
	pending := &sleepCycle{ID: uuid.NewString(), Request: sleepTestRequest(), State: "queued"}
	completed := &sleepCycle{ID: uuid.NewString(), Request: sleepTestRequest(), State: "queued"}
	for _, c := range []*sleepCycle{pending, completed} {
		if err := st.save(c); err != nil {
			t.Fatal(err)
		}
	}
	outcome := []byte(`{"status":"ok","cycle_id":"` + completed.ID + `","adapter_digest":"test"}`)
	if err := os.WriteFile(filepath.Join(st.dir("lab", completed.ID), "outcome.json"), outcome, 0600); err != nil {
		t.Fatal(err)
	}
	st, err = newSleepCycleStore(root)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := st.load("lab", pending.ID)
	if got.State != "interrupted" {
		t.Fatal(got.State)
	}
	got, _ = st.load("lab", completed.ID)
	if got.State != "candidate" {
		t.Fatal(got.State)
	}
	if _, err = st.load("other", completed.ID); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("namespace leaked: %v", err)
	}
	if _, err = st.load("../lab", completed.ID); err == nil {
		t.Fatal("accepted traversal")
	}
	info, _ := os.Stat(filepath.Join(st.dir("lab", completed.ID), "cycle.json"))
	if info.Mode().Perm() != 0600 {
		t.Fatal(info.Mode())
	}
}
func TestSleepSubmitDefersAndDeduplicates(t *testing.T) {
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("ZEROLLAMA_TRAINING_WAIT_INFERENCE_IDLE", "1")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched := InitScheduler(ctx)
	sched.pending.Push(&LlmRequest{ctx: ctx, model: &Model{ModelPath: "/tmp/m"}})
	s := &Server{sched: sched, training: &trainingworker.Client{}}
	s.trainingDefer = newTrainingDeferQueue(s)
	req := sleepTestRequest()
	req.ExportGGUF, req.ExportQuant = true, "f16"
	req.Recipe, req.TeacherContext = "on_policy_distill_v1", "user_reference_v1"
	rate := 2e-5
	req.LearningRate = &rate
	weight := 2.5
	req.RetentionObjective, req.RetentionWeight = "parent_kl_v1", &weight
	req.RetentionExamples = []sleepExample{{SourceID: "dev", Prompt: "Separate question", Response: "answer"}}
	raw, _ := json.Marshal(req)
	opts := TrainingSubmitOptions{Priority: TrainingPriorityLow}
	first, err := s.submitTrainingJob(ctx, "sleep", raw, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !first.Queued || first.CycleID == "" {
		t.Fatalf("%+v", first)
	}
	again, err := s.submitTrainingJob(ctx, "sleep", raw, opts)
	if err != nil || first != again {
		t.Fatalf("duplicate %+v %v", again, err)
	}
	snap, ok := s.trainingDefer.lookupSnapshot(first.JobID)
	if !ok || snap.kind != "sleep" {
		t.Fatal("sleep fell through to train")
	}
	var payload map[string]any
	if err = json.Unmarshal(snap.payload, &payload); err != nil {
		t.Fatal(err)
	}
	if payload["retention_objective"] != "parent_kl_v1" || payload["retention_weight"] != weight {
		t.Fatal(payload)
	}
	if payload["learning_rate"] != 2e-5 || len(payload["retention_examples"].([]any)) != 1 || payload["teacher_context"] != "user_reference_v1" || payload["export_quant"] != "f16" || payload["cycle_id"] != first.CycleID || payload["output_dir"] != s.sleepStore.dir("lab", first.CycleID) {
		t.Fatal(payload)
	}
	req.Examples[0].Response = "changed"
	raw, _ = json.Marshal(req)
	if _, err = s.submitTrainingJob(ctx, "sleep", raw, opts); !errors.Is(err, errSleepConflict) {
		t.Fatalf("changed retry: %v", err)
	}
	req.IdempotencyKey = "second"
	raw, _ = json.Marshal(req)
	if _, err = s.submitTrainingJob(ctx, "sleep", raw, opts); !errors.Is(err, errSleepConflict) {
		t.Fatalf("parallel cycle: %v", err)
	}
}
func TestSleepHTTPDisabledAndUnknownKind(t *testing.T) {
	t.Setenv("ZEROLLAMA_SLEEP", "0")
	gin.SetMode(gin.TestMode)
	s := &Server{training: &trainingworker.Client{}}
	router := gin.New()
	s.registerTrainingRoutes(router)
	for _, tc := range []struct {
		kind string
		code int
	}{{"sleep", 503}, {"slep", 400}} {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/api/train/jobs", bytes.NewBufferString(`{"kind":"`+tc.kind+`","payload":{}}`))
		req.Header.Set("Content-Type", "application/json")
		router.ServeHTTP(w, req)
		if w.Code != tc.code {
			t.Fatalf("%s: %d %s", tc.kind, w.Code, w.Body.String())
		}
	}
}

func TestSleepCancelledDeferredCycleReleasesNamespace(t *testing.T) {
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("ZEROLLAMA_TRAINING_WAIT_INFERENCE_IDLE", "1")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched := InitScheduler(ctx)
	sched.pending.Push(&LlmRequest{ctx: ctx, model: &Model{ModelPath: "/tmp/m"}})
	s := &Server{sched: sched, training: &trainingworker.Client{}}
	s.trainingDefer = newTrainingDeferQueue(s)
	req := sleepTestRequest()
	raw, _ := json.Marshal(req)
	opts := TrainingSubmitOptions{Priority: TrainingPriorityLow}
	first, err := s.submitTrainingJob(ctx, "sleep", raw, opts)
	if err != nil {
		t.Fatal(err)
	}
	if ok, err := s.cancelDeferredTrainingJob(first.JobID); !ok || err != nil {
		t.Fatalf("cancel: %v", err)
	}
	req.IdempotencyKey = "after-cancel"
	raw, _ = json.Marshal(req)
	second, err := s.submitTrainingJob(ctx, "sleep", raw, opts)
	if err != nil || second.CycleID == first.CycleID {
		t.Fatalf("%+v %v", second, err)
	}
	old, err := s.sleepStore.load("lab", first.CycleID)
	if err != nil || old.State != "cancelled" {
		t.Fatalf("%+v %v", old, err)
	}
}

func TestSleepParentLineageAndCorrection(t *testing.T) {
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("ZEROLLAMA_TRAINING_WAIT_INFERENCE_IDLE", "1")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched := InitScheduler(ctx)
	sched.pending.Push(&LlmRequest{ctx: ctx, model: &Model{ModelPath: "/tmp/m"}})
	s := &Server{sched: sched, training: &trainingworker.Client{}}
	s.trainingDefer = newTrainingDeferQueue(s)
	st, err := s.getSleepStore()
	if err != nil {
		t.Fatal(err)
	}
	parent := &sleepCycle{ID: uuid.NewString(), Request: sleepTestRequest(), State: "candidate", Result: json.RawMessage(`{"adapter_digest":"verified-digest"}`), Replay: []sleepExample{{SourceID: "old", Prompt: "old code?", Response: "retained"}}}
	if err = st.save(parent); err != nil {
		t.Fatal(err)
	}
	r := sleepTestRequest()
	r.IdempotencyKey = "child"
	r.ParentCycle = parent.ID
	r.Examples[0].Response = "corrected"
	r.RetentionExamples = []sleepExample{{SourceID: "dev", Prompt: "Separate question", Response: "answer"}}
	changedPool, _ := json.Marshal(r)
	if _, err := s.submitTrainingJob(ctx, "sleep", changedPool, TrainingSubmitOptions{}); !errors.Is(err, errTrainingInput) {
		t.Fatalf("accepted changed parent retention pool: %v", err)
	}
	r.RetentionExamples = nil
	raw, _ := json.Marshal(r)
	res, err := s.submitTrainingJob(ctx, "sleep", raw, TrainingSubmitOptions{Priority: TrainingPriorityLow})
	if err != nil {
		t.Fatal(err)
	}
	child, err := st.load("lab", res.CycleID)
	if err != nil {
		t.Fatal(err)
	}
	if len(child.Replay) != 1 || child.Replay[0].SourceID != "old" {
		t.Fatalf("stale source replayed: %+v", child.Replay)
	}
	job, _ := s.trainingDefer.lookupSnapshot(res.JobID)
	var payload map[string]any
	if err = json.Unmarshal(job.payload, &payload); err != nil {
		t.Fatal(err)
	}
	if payload["adapter_digest"] != "verified-digest" || payload["adapter_path"] != filepath.Join(st.dir("lab", parent.ID), "lora_adapter") {
		t.Fatal(payload)
	}
	r.Namespace = "other"
	raw, _ = json.Marshal(r)
	if _, err = s.submitTrainingJob(ctx, "sleep", raw, TrainingSubmitOptions{}); !errors.Is(err, errTrainingInput) {
		t.Fatalf("cross-namespace parent: %v", err)
	}
}

func TestSleepDistillationValidation(t *testing.T) {
	r := sleepTestRequest()
	r.Recipe = "on_policy_distill_v1"
	raw, _ := json.Marshal(r)
	got, err := decodeSleepRequest(raw)
	if err != nil || got.DistillMaxTokens != 32 || got.DistillWeight != 0.5 {
		t.Fatalf("defaults: %+v %v", got, err)
	}
	for _, change := range []func(*sleepRequest){
		func(r *sleepRequest) { r.UseQlora = true },
		func(r *sleepRequest) { r.TeacherContext = "unknown" },
		func(r *sleepRequest) { r.Recipe = ""; r.TeacherContext = "user_reference_v1" },
		func(r *sleepRequest) { r.DistillMaxTokens = 65 },
		func(r *sleepRequest) { r.DistillWeight = -1 },
		func(r *sleepRequest) { r.DistillWeight = 1.1 },
		func(r *sleepRequest) { r.Recipe = "unknown" },
		func(r *sleepRequest) { r.Recipe = ""; r.DistillWeight = .5 },
	} {
		invalid := r
		change(&invalid)
		raw, _ := json.Marshal(invalid)
		if _, err := decodeSleepRequest(raw); err == nil {
			t.Fatalf("accepted %+v", invalid)
		}
	}
	defaultHash := sleepHash(got)
	r.TeacherContext = "system_reference_v1"
	raw, _ = json.Marshal(r)
	got, err = decodeSleepRequest(raw)
	if err != nil || sleepHash(got) != defaultHash {
		t.Fatal("default teacher identity changed", err)
	}
	r.TeacherContext = "user_reference_v1"
	raw, _ = json.Marshal(r)
	got, err = decodeSleepRequest(raw)
	if err != nil || sleepHash(got) == defaultHash {
		t.Fatal("new teacher identity missing", err)
	}
	r.TeacherContext = ""
	r.Recipe = "sft_rehearsal_v1"
	raw, _ = json.Marshal(r)
	got, err = decodeSleepRequest(raw)
	if err != nil || got.Recipe != "" {
		t.Fatalf("baseline normalization: %+v %v", got, err)
	}
}
