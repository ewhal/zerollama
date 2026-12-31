package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/ollama/ollama/envconfig"
)

func (s *Server) getSleepStore() (*sleepCycleStore, error) {
	if !envconfig.Bool("ZEROLLAMA_SLEEP")() {
		return nil, errSleepDisabled
	}
	s.sleepOnce.Do(func() { s.sleepStore, s.sleepErr = newSleepCycleStore(filepath.Join(envconfig.Models(), "sleep")) })
	return s.sleepStore, s.sleepErr
}

func decodeSleepRequest(payload []byte) (sleepRequest, error) {
	var r sleepRequest
	bad := func(msg string) (sleepRequest, error) { return r, fmt.Errorf("%w: %s", errTrainingInput, msg) }
	if len(payload) > 2<<20 {
		return bad("sleep payload exceeds 2 MiB")
	}
	dec := json.NewDecoder(bytes.NewReader(payload))
	dec.DisallowUnknownFields()
	// Distinguish omitted retention options from explicit JSON null.
	input := struct {
		*sleepRequest
		RetentionObjective json.RawMessage `json:"retention_objective"`
		RetentionWeight    json.RawMessage `json:"retention_weight"`
	}{sleepRequest: &r}
	if err := dec.Decode(&input); err != nil {
		return bad(err.Error())
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return bad("expected one JSON object")
	}
	if !sleepNamespace.MatchString(r.Namespace) || len(r.IdempotencyKey) < 1 || len(r.IdempotencyKey) > 128 {
		return bad("namespace and idempotency_key are required")
	}
	if !r.Approved {
		return bad("approved must be true for explicitly approved examples")
	}
	if !sleepModel.MatchString(r.ModelName) || len(r.ModelName) > 256 || !sleepRevision.MatchString(r.Revision) {
		return bad("model_name and a pinned 40-character HF revision are required")
	}
	if r.ParentCycle != "" && !validSleepID(r.ParentCycle) {
		return bad("invalid parent_cycle")
	}
	if r.ExportQuant != "" && !r.ExportGGUF {
		return bad("export_quant requires export_gguf")
	}
	switch r.ExportQuant {
	case "", "f16", "q8_0":
	case "q4_k_m":
		// Preserve existing request hashes for the unchanged default.
		r.ExportQuant = ""
	default:
		return bad("export_quant must be f16, q8_0, or q4_k_m")
	}
	if r.Recipe == "sft_rehearsal_v1" {
		r.Recipe = ""
	}
	switch r.Recipe {
	case "":
		if r.DistillMaxTokens != 0 || r.DistillWeight != 0 || r.TeacherContext != "" {
			return bad("distillation parameters require on_policy_distill_v1")
		}
	case "on_policy_distill_v1":
		switch r.TeacherContext {
		case "", "user_reference_v1":
		case "system_reference_v1":
			r.TeacherContext = "" // Preserve the original request identity.
		default:
			return bad("unknown teacher_context")
		}
		if r.DistillMaxTokens == 0 {
			r.DistillMaxTokens = 32
		}
		if r.DistillWeight == 0 {
			r.DistillWeight = 0.5
		}
		if r.UseQlora || r.DistillMaxTokens < 1 || r.DistillMaxTokens > 64 || r.DistillWeight <= 0 || r.DistillWeight > 1 {
			return bad("on-policy v1 requires non-QLoRA, rollout 1..64, weight (0,1]")
		}
	default:
		return bad("unknown sleep recipe")
	}
	if input.RetentionObjective != nil {
		if string(input.RetentionObjective) == "null" || json.Unmarshal(input.RetentionObjective, &r.RetentionObjective) != nil {
			return bad("retention_objective must be a string")
		}
	}
	if r.RetentionObjective != "" {
		if r.RetentionObjective != "parent_kl_v1" {
			return bad("unknown retention_objective")
		}
		if r.Recipe != "on_policy_distill_v1" || len(r.RetentionExamples) == 0 {
			return bad("retention_objective requires on_policy_distill_v1 and retention_examples")
		}
	}
	if input.RetentionWeight != nil {
		if r.RetentionObjective == "" {
			return bad("retention_weight requires retention_objective")
		}
		var weight float64
		if json.Unmarshal(input.RetentionWeight, &weight) != nil || weight <= 0 || weight > 10 {
			return bad("retention_weight must be a number in (0,10]")
		}
		if weight != 1 {
			r.RetentionWeight = &weight // Omit the default from the request identity.
		}
	}
	if r.MaxSteps == 0 {
		r.MaxSteps = 50
	}
	if r.LearningRate != nil {
		if *r.LearningRate < 1e-7 || *r.LearningRate > 1e-3 {
			return bad("learning_rate must be between 1e-7 and 1e-3")
		}
		if *r.LearningRate == 2e-4 {
			r.LearningRate = nil // Preserve the original default request identity.
		}
	}
	if r.MaxLength == 0 {
		r.MaxLength = 512
	}
	if r.MaxExamples == 0 {
		r.MaxExamples = 256
	}
	if r.MaxSteps < 1 || r.MaxSteps > 1000 || r.MaxLength < 64 || r.MaxLength > 2048 || r.MaxExamples < 2 || r.MaxExamples > 512 || r.Seed < 0 {
		return bad("limits: steps 1..1000, length 64..2048, examples 2..512, seed >= 0")
	}
	if len(r.Examples) == 0 || len(r.Examples) > 512 {
		return bad("examples must contain 1..512 approved prompt/response records")
	}
	if len(r.RetentionExamples) > 128 || (len(r.RetentionExamples) > 0 && r.MaxExamples < 4) {
		return bad("retention_examples allows at most 128 records and requires max_examples >= 4")
	}
	sources := map[string]bool{}
	for _, e := range r.Examples {
		if strings.TrimSpace(e.SourceID) == "" || len(e.SourceID) > 256 || strings.TrimSpace(e.Prompt) == "" || strings.TrimSpace(e.Response) == "" || len(e.Prompt)+len(e.Response) > 32768 {
			return bad("each example requires a source_id, prompt and response (at most 32 KiB)")
		}
		key := e.SourceID + "\x00" + e.Prompt
		if sources[key] {
			return bad("duplicate source/prompt in examples")
		}
		sources[key] = true
	}
	retentionSources, retentionPrompts := map[string]bool{}, map[string]bool{}
	for _, e := range r.Examples {
		retentionSources[e.SourceID] = true
		retentionPrompts[strings.ToLower(strings.Join(strings.Fields(e.Prompt), " "))] = true
	}
	for _, e := range r.RetentionExamples {
		prompt := strings.ToLower(strings.Join(strings.Fields(e.Prompt), " "))
		if strings.TrimSpace(e.SourceID) == "" || len(e.SourceID) > 256 || prompt == "" || strings.TrimSpace(e.Response) == "" || len(e.Prompt)+len(e.Response) > 32768 {
			return bad("invalid retention example")
		}
		if retentionSources[e.SourceID] || retentionPrompts[prompt] {
			return bad("retention sources/prompts must be unique and disjoint from knowledge")
		}
		retentionSources[e.SourceID], retentionPrompts[prompt] = true, true
	}
	return r, nil
}

// prepare is serialized with submit, so retries cannot enqueue a second job.
// The inline examples are the initial immutable journal snapshot; document
// ingestion and automatic chat capture are deliberately separate future work.
func (s *Server) submitSleepJob(ctx context.Context, payload json.RawMessage, opts TrainingSubmitOptions) (TrainingSubmitResult, error) {
	st, err := s.getSleepStore()
	if err != nil {
		return TrainingSubmitResult{}, err
	}
	r, err := decodeSleepRequest(payload)
	if err != nil {
		return TrainingSubmitResult{}, err
	}
	if opts.Priority.bypassesIdleWait() {
		return TrainingSubmitResult{}, fmt.Errorf("%w: sleep cannot bypass training admission", errTrainingInput)
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	paths, err := filepath.Glob(filepath.Join(st.root, r.Namespace, "*", "cycle.json"))
	if err != nil {
		return TrainingSubmitResult{}, err
	}
	hash := sleepHash(r)
	var busy bool
	for _, path := range paths {
		c, err := st.load(r.Namespace, filepath.Base(filepath.Dir(path)))
		if err == nil {
			err = s.reconcileSleepJob(ctx, st, c)
		}
		if err != nil {
			return TrainingSubmitResult{}, err
		}
		if c.Request.IdempotencyKey == r.IdempotencyKey {
			if c.RequestHash != hash {
				return TrainingSubmitResult{}, fmt.Errorf("%w: idempotency key has different input", errSleepConflict)
			}
			return TrainingSubmitResult{JobID: c.JobID, Queued: c.Queued, Priority: opts.Priority, CycleID: c.ID}, nil
		}
		if c.State == "queued" || c.State == "submitting" {
			busy = true
		}
	}
	if busy {
		return TrainingSubmitResult{}, fmt.Errorf("%w: namespace already has an unfinished cycle", errSleepConflict)
	}
	c := &sleepCycle{ID: uuid.NewString(), Request: r, RequestHash: hash, CreatedAt: time.Now().UTC(), State: "submitting"}
	work := map[string]any{"recipe": r.Recipe, "distill_max_tokens": r.DistillMaxTokens, "distill_weight": r.DistillWeight, "cycle_id": c.ID, "output_dir": st.dir(r.Namespace, c.ID), "model_name": r.ModelName, "revision": r.Revision, "examples": r.Examples, "max_steps": r.MaxSteps, "max_length": r.MaxLength, "max_examples": r.MaxExamples, "seed": r.Seed, "use_qlora": r.UseQlora, "export_gguf": r.ExportGGUF}
	if r.ExportQuant != "" {
		work["export_quant"] = r.ExportQuant
	}
	if r.TeacherContext != "" {
		work["teacher_context"] = r.TeacherContext
	}
	if r.RetentionObjective != "" {
		work["retention_objective"] = r.RetentionObjective
	}
	if r.RetentionWeight != nil {
		work["retention_weight"] = *r.RetentionWeight
	}
	if r.LearningRate != nil {
		work["learning_rate"] = *r.LearningRate
	}
	if len(r.RetentionExamples) > 0 {
		work["retention_examples"] = r.RetentionExamples
	}
	if r.ParentCycle != "" {
		parent, err := st.load(r.Namespace, r.ParentCycle)
		if err != nil {
			return TrainingSubmitResult{}, fmt.Errorf("%w: parent unavailable", errTrainingInput)
		}
		if parent.State != "candidate" || parent.Request.ModelName != r.ModelName || parent.Request.Revision != r.Revision {
			return TrainingSubmitResult{}, fmt.Errorf("%w: parent must be a completed candidate with the same pinned base", errTrainingInput)
		}
		if !slices.Equal(parent.Request.RetentionExamples, r.RetentionExamples) {
			return TrainingSubmitResult{}, fmt.Errorf("%w: retention_examples must match the parent; start a new lineage to change the pool", errTrainingInput)
		}
		var result struct {
			AdapterDigest string `json:"adapter_digest"`
		}
		if err = json.Unmarshal(parent.Result, &result); err != nil || result.AdapterDigest == "" {
			return TrainingSubmitResult{}, fmt.Errorf("%w: parent adapter digest missing", errTrainingInput)
		}
		work["adapter_path"] = filepath.Join(st.dir(r.Namespace, parent.ID), "lora_adapter")
		work["adapter_digest"] = result.AdapterDigest
		// The bounded journal carries original provenance. Current corrections replace
		// earlier examples with the same source ID rather than rehearsing stale facts.
		replaced := map[string]bool{}
		for _, e := range r.Examples {
			replaced[e.SourceID] = true
		}
		for _, e := range append(parent.Replay, parent.Request.Examples...) {
			if !replaced[e.SourceID] {
				c.Replay = append(c.Replay, e)
			}
		}
		if len(c.Replay) > 512 {
			c.Replay = c.Replay[len(c.Replay)-512:]
		}
	}
	work["replay"] = c.Replay
	raw, err := json.Marshal(work)
	if err != nil {
		return TrainingSubmitResult{}, err
	}
	if err = st.save(c); err != nil {
		return TrainingSubmitResult{}, err
	}
	res, submitErr := s.submitTrainingJobRaw(ctx, "sleep", raw, opts)
	if submitErr != nil {
		c.State = "failed"
		c.Error = submitErr.Error()
	} else {
		c.JobID = res.JobID
		c.Queued = res.Queued
		c.State = "queued"
	}
	if err = st.save(c); err != nil {
		return TrainingSubmitResult{}, err
	}
	res.CycleID = c.ID
	return res, submitErr
}

func (s *Server) sleepHTTPStatus(ctx *gin.Context) {
	st, err := s.getSleepStore()
	if err != nil {
		ctx.JSON(http.StatusServiceUnavailable, gin.H{"error": err.Error()})
		return
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	c, err := st.load(ctx.Query("namespace"), ctx.Param("id"))
	if err != nil {
		code := http.StatusInternalServerError
		if errors.Is(err, os.ErrNotExist) {
			code = http.StatusNotFound
		}
		if errors.Is(err, errTrainingInput) {
			code = http.StatusBadRequest
		}
		ctx.JSON(code, gin.H{"error": err.Error()})
		return
	}
	if err = s.reconcileSleepJob(ctx.Request.Context(), st, c); err != nil {
		ctx.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	// Embed the unchanged cycle shape while exposing locally recorded evidence.
	ctx.JSON(http.StatusOK, struct {
		*sleepCycle
		Assessment *sleepAssessmentSummary `json:"assessment,omitempty"`
	}{c, readSleepAssessment(st.dir(c.Request.Namespace, c.ID), c)})
}

// Called under the store lock by both status and submission. Cancelled/dead jobs
// must release the namespace even if the operator never polls their status.
func (s *Server) reconcileSleepJob(ctx context.Context, st *sleepCycleStore, c *sleepCycle) error {
	if c.State != "queued" || c.JobID == "" || s.training == nil {
		return nil
	}
	var raw []byte
	var err error
	if isDeferredTrainingJobID(c.JobID) {
		raw, err = s.deferredTrainingJobStatusJSON(ctx, c.JobID)
	} else {
		raw, err = s.training.JobTrainingStatusJSON(ctx, c.JobID)
	}
	if err != nil {
		return nil
	} // A failed health probe cannot release a live lease.
	var wrap struct {
		Job struct {
			Status string `json:"status"`
			Error  string `json:"error"`
		} `json:"job"`
	}
	if err = json.Unmarshal(raw, &wrap); err != nil {
		return err
	}
	if wrap.Job.Status == "cancelled" || wrap.Job.Status == "failed" {
		c.State, c.Error = wrap.Job.Status, wrap.Job.Error
		return st.save(c)
	}
	return nil
}
