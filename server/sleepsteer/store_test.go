package sleepsteer

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
)

func newTestStore(t *testing.T) *Store {
	t.Helper()
	s, err := NewStore(filepath.Join(t.TempDir(), "sleep-steer"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	return s
}

func samplePassReport() AssessmentReport {
	return EvaluateAssessment(
		[]ProbeScore{{Name: "target-1", Baseline: 0.40, Candidate: 0.70, HeldOut: true}},
		[]ProbeScore{{Name: "ret-1", Baseline: 0.90, Candidate: 0.89}},
		DefaultAssessmentGate(),
	)
}

func sampleFailReport() AssessmentReport {
	return EvaluateAssessment(
		[]ProbeScore{{Name: "target-1", Baseline: 0.50, Candidate: 0.51}},
		[]ProbeScore{{Name: "ret-1", Baseline: 0.90, Candidate: 0.70}},
		DefaultAssessmentGate(),
	)
}

func TestValidateNamespace(t *testing.T) {
	ns, err := ValidateNamespace("")
	if err != nil || ns != DefaultNamespace {
		t.Fatalf("empty namespace => (%q, %v), want (%q, nil)", ns, err, DefaultNamespace)
	}

	valid := []string{"a", "default", "agent_1.prod-2", strings.Repeat("a", 64)}
	for _, v := range valid {
		got, err := ValidateNamespace(v)
		if err != nil || got != v {
			t.Fatalf("ValidateNamespace(%q) = (%q, %v), want valid", v, got, err)
		}
	}

	invalid := []string{
		"..",
		"../escape",
		"a/b",
		`a\b`,
		".hidden",
		"-leading-dash",
		"_leading_under",
		"has space",
		" ",
		strings.Repeat("a", 65),
	}
	for _, bad := range invalid {
		if _, err := ValidateNamespace(bad); !errors.Is(err, ErrInvalidNamespace) {
			t.Fatalf("ValidateNamespace(%q) err = %v, want ErrInvalidNamespace", bad, err)
		}
	}
}

func TestCreateCycle_Validation(t *testing.T) {
	s := newTestStore(t)

	nan32 := float32(math.NaN())
	inf32 := float32(math.Inf(1))
	zero32 := float32(0)
	one32 := float32(1)
	tooMany := make([]api.NeuronPushRequest, api.MaxNeuronPushes+1)
	for i := range tooMany {
		tooMany[i] = makeDenseAdd(i, i, 1.0)
	}

	cases := []struct {
		name string
		req  CreateCycleRequest
		want error
	}{
		{
			name: "missing model name",
			req:  CreateCycleRequest{Neurons: []api.NeuronPushRequest{makeDenseAdd(1, 2, 1.0)}},
			want: ErrInvalidRequest,
		},
		{
			name: "empty neurons",
			req:  CreateCycleRequest{ModelName: "llama3:8b"},
			want: ErrInvalidRequest,
		},
		{
			name: "exceeds max neurons",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: tooMany},
			want: ErrInvalidRequest,
		},
		{
			name: "invalid namespace traversal",
			req:  CreateCycleRequest{Namespace: "../bad", ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{makeDenseAdd(1, 2, 1.0)}},
			want: ErrInvalidNamespace,
		},
		{
			name: "missing layer and id",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Raw: float32Ptr(1.0)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "missing raw and dose when id omitted",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "raw and dose conflict",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Raw: float32Ptr(1.0), Dose: float32Ptr(0.5)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "mul without dose",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Mode: api.NeuronModeMul, Raw: float32Ptr(0.5)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "bad mode",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Mode: "bogus", Raw: float32Ptr(1.0)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "bad id format",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{ID: "not-a-neuron"}}},
			want: ErrInvalidRequest,
		},
		{
			name: "negative layer",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(-1), N: intPtr(2), Raw: float32Ptr(1.0)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "expert below ExpertShared",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), Expert: intPtr(-2), N: intPtr(2), Raw: float32Ptr(1.0)}}},
			want: ErrInvalidRequest,
		},
		{
			name: "NaN raw",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Raw: &nan32}}},
			want: ErrInvalidRequest,
		},
		{
			name: "Inf dose",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Dose: &inf32}}},
			want: ErrInvalidRequest,
		},
		{
			name: "only no-op add raw=0",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Raw: &zero32}}},
			want: ErrInvalidRequest,
		},
		{
			name: "only no-op mul dose=1",
			req:  CreateCycleRequest{ModelName: "llama3:8b", Neurons: []api.NeuronPushRequest{{Layer: intPtr(1), N: intPtr(2), Mode: api.NeuronModeMul, Dose: &one32}}},
			want: ErrInvalidRequest,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := s.CreateCycle(tc.req)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}

	// Catalog ID without raw/dose and mul silence (dose=0) are both valid.
	c, reused, err := s.CreateCycle(CreateCycleRequest{
		ModelName: "llama3:8b",
		Neurons: []api.NeuronPushRequest{
			{ID: "L9.N7601"},
			{Layer: intPtr(4), Expert: intPtr(api.ExpertShared), N: intPtr(12), Mode: api.NeuronModeMul, Dose: &zero32},
		},
	})
	if err != nil || reused || c == nil {
		t.Fatalf("valid catalog+mul-silence cycle failed: c=%v reused=%v err=%v", c, reused, err)
	}
}

func TestCreateCycle_IdempotencyAndLineage(t *testing.T) {
	s := newTestStore(t)

	req1 := CreateCycleRequest{
		Namespace:      "agent-a",
		IdempotencyKey: "run-001",
		ModelName:      "qwen3:8b",
		BlobDigest:     "sha256:aaa",
		Fingerprint:    ModelFingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLength: 4096, FeedForwardLength: 12288},
		Source:         "sleep-trainer",
		Notes:          "initial cycle",
		Neurons:        []api.NeuronPushRequest{{Layer: intPtr(10), N: intPtr(500), Raw: float32Ptr(1.5)}}, // omitted mode normalizes to add
	}

	c1, reused, err := s.CreateCycle(req1)
	if err != nil {
		t.Fatalf("CreateCycle req1: %v", err)
	}
	if reused {
		t.Fatalf("expected reused=false on first create")
	}
	if c1.Status != StatusCandidate {
		t.Fatalf("Status = %q, want %q", c1.Status, StatusCandidate)
	}

	// Identical normalized payload (explicit mode: add) returns existing cycle with reused=true.
	req1Same := req1
	req1Same.Neurons = []api.NeuronPushRequest{{Layer: intPtr(10), N: intPtr(500), Raw: float32Ptr(1.5), Mode: api.NeuronModeAdd}}
	c1Dup, reused, err := s.CreateCycle(req1Same)
	if err != nil {
		t.Fatalf("CreateCycle idempotent replay: %v", err)
	}
	if !reused {
		t.Fatalf("expected reused=true on idempotent replay")
	}
	if c1Dup.CycleID != c1.CycleID {
		t.Fatalf("CycleID mismatch: got %q, want %q", c1Dup.CycleID, c1.CycleID)
	}

	// Same idempotency key with different payload => ErrIdempotencyConflict.
	req1Conflict := req1
	req1Conflict.Neurons = []api.NeuronPushRequest{makeDenseAdd(10, 500, 2.5)}
	if _, _, err := s.CreateCycle(req1Conflict); !errors.Is(err, ErrIdempotencyConflict) {
		t.Fatalf("expected ErrIdempotencyConflict, got %v", err)
	}

	// Parent lineage: missing parent => ErrNotFound.
	_, _, err = s.CreateCycle(CreateCycleRequest{
		Namespace:     "agent-a",
		ParentCycleID: "cyc_missing",
		ModelName:     "qwen3:8b",
		BlobDigest:    "sha256:aaa",
		Neurons:       []api.NeuronPushRequest{makeDenseAdd(11, 501, 1.0)},
	})
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing parent err = %v, want ErrNotFound", err)
	}

	// Parent lineage: parent in different namespace => ErrNotFound.
	_, _, err = s.CreateCycle(CreateCycleRequest{
		Namespace:     "agent-b",
		ParentCycleID: c1.CycleID,
		ModelName:     "qwen3:8b",
		BlobDigest:    "sha256:aaa",
		Neurons:       []api.NeuronPushRequest{makeDenseAdd(11, 501, 1.0)},
	})
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("cross-namespace parent err = %v, want ErrNotFound", err)
	}

	// Parent lineage: mismatched BlobDigest => ErrInvalidRequest.
	_, _, err = s.CreateCycle(CreateCycleRequest{
		Namespace:     "agent-a",
		ParentCycleID: c1.CycleID,
		ModelName:     "qwen3:8b",
		BlobDigest:    "sha256:bbb",
		Neurons:       []api.NeuronPushRequest{makeDenseAdd(11, 501, 1.0)},
	})
	if !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("mismatched parent blob err = %v, want ErrInvalidRequest", err)
	}

	// Parent lineage: mismatched ModelName => ErrInvalidRequest.
	_, _, err = s.CreateCycle(CreateCycleRequest{
		Namespace:     "agent-a",
		ParentCycleID: c1.CycleID,
		ModelName:     "llama3:8b",
		BlobDigest:    "sha256:aaa",
		Neurons:       []api.NeuronPushRequest{makeDenseAdd(11, 501, 1.0)},
	})
	if !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("mismatched parent model err = %v, want ErrInvalidRequest", err)
	}

	// Valid child cycle.
	c2, _, err := s.CreateCycle(CreateCycleRequest{
		Namespace:     "agent-a",
		ParentCycleID: c1.CycleID,
		ModelName:     "qwen3:8b",
		BlobDigest:    "sha256:aaa",
		Neurons:       []api.NeuronPushRequest{makeDenseAdd(11, 501, 1.0)},
	})
	if err != nil {
		t.Fatalf("valid child cycle: %v", err)
	}
	if c2.ParentCycleID != c1.CycleID {
		t.Fatalf("ParentCycleID = %q, want %q", c2.ParentCycleID, c1.CycleID)
	}

	// ListCycles returns newest-first.
	list, err := s.ListCycles("agent-a")
	if err != nil {
		t.Fatalf("ListCycles: %v", err)
	}
	if len(list) != 2 || list[0].CycleID != c2.CycleID || list[1].CycleID != c1.CycleID {
		t.Fatalf("unexpected ListCycles order: %+v", list)
	}
}

func TestLifecycle_AssessActivateRollbackResetAndPersistence(t *testing.T) {
	root := filepath.Join(t.TempDir(), "sleep-steer")
	s, err := NewStore(root)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	// Initially no active profile and rollback returns ErrNothingToRollback.
	if act, err := s.GetActive(""); err != nil || act != nil {
		t.Fatalf("initial GetActive = (%v, %v), want (nil, nil)", act, err)
	}
	if _, err := s.Rollback(""); !errors.Is(err, ErrNothingToRollback) {
		t.Fatalf("initial Rollback err = %v, want ErrNothingToRollback", err)
	}

	c1, _, err := s.CreateCycle(CreateCycleRequest{
		ModelName:  "llama3:8b",
		BlobDigest: "sha256:111",
		Neurons:    []api.NeuronPushRequest{makeDenseAdd(5, 100, 1.0)},
	})
	if err != nil {
		t.Fatalf("create c1: %v", err)
	}

	// Activating unassessed without force => ErrAssessmentRequired.
	if _, err := s.Activate("", c1.CycleID, false); !errors.Is(err, ErrAssessmentRequired) {
		t.Fatalf("Activate unassessed err = %v, want ErrAssessmentRequired", err)
	}

	// Failing assessment => StatusFailed and Activate without force => ErrAssessmentFailed.
	c1Failed, err := s.RecordAssessment("", c1.CycleID, sampleFailReport())
	if err != nil {
		t.Fatalf("RecordAssessment fail: %v", err)
	}
	if c1Failed.Status != StatusFailed {
		t.Fatalf("Status = %q, want %q", c1Failed.Status, StatusFailed)
	}
	if _, err := s.Activate("", c1.CycleID, false); !errors.Is(err, ErrAssessmentFailed) {
		t.Fatalf("Activate failed err = %v, want ErrAssessmentFailed", err)
	}

	// Passing assessment => StatusAssessed and Activate succeeds.
	c1Assessed, err := s.RecordAssessment("", c1.CycleID, samplePassReport())
	if err != nil {
		t.Fatalf("RecordAssessment pass: %v", err)
	}
	if c1Assessed.Status != StatusAssessed {
		t.Fatalf("Status = %q, want %q", c1Assessed.Status, StatusAssessed)
	}

	p1, err := s.Activate("", c1.CycleID, false)
	if err != nil {
		t.Fatalf("Activate c1: %v", err)
	}
	if p1.ActiveCycleID != c1.CycleID || p1.Namespace != DefaultNamespace || p1.Forced {
		t.Fatalf("unexpected active profile p1: %+v", p1)
	}
	if len(p1.PreviousCycleIDs) != 0 {
		t.Fatalf("expected empty PreviousCycleIDs, got %v", p1.PreviousCycleIDs)
	}

	// Re-activating same cycle does not duplicate it onto PreviousCycleIDs.
	p1Again, err := s.Activate("", c1.CycleID, false)
	if err != nil {
		t.Fatalf("Re-activate c1: %v", err)
	}
	if len(p1Again.PreviousCycleIDs) != 0 {
		t.Fatalf("re-activating same cycle polluted PreviousCycleIDs: %v", p1Again.PreviousCycleIDs)
	}

	// Create c2 and force-activate without assessment.
	c2, _, err := s.CreateCycle(CreateCycleRequest{
		ModelName:  "llama3:8b",
		BlobDigest: "sha256:111",
		Neurons:    []api.NeuronPushRequest{makeDenseAdd(6, 200, 2.0)},
	})
	if err != nil {
		t.Fatalf("create c2: %v", err)
	}
	p2, err := s.Activate("", c2.CycleID, true)
	if err != nil {
		t.Fatalf("force Activate c2: %v", err)
	}
	if p2.ActiveCycleID != c2.CycleID || !p2.Forced {
		t.Fatalf("unexpected p2: %+v", p2)
	}
	if len(p2.PreviousCycleIDs) != 1 || p2.PreviousCycleIDs[0] != c1.CycleID {
		t.Fatalf("PreviousCycleIDs = %v, want [%s]", p2.PreviousCycleIDs, c1.CycleID)
	}

	// Re-open store from disk to verify persistence.
	s2, err := NewStore(root)
	if err != nil {
		t.Fatalf("reopen NewStore: %v", err)
	}
	gotActive, err := s2.GetActive("")
	if err != nil || gotActive == nil || gotActive.ActiveCycleID != c2.CycleID {
		t.Fatalf("reloaded GetActive = (%+v, %v), want c2", gotActive, err)
	}

	// Rollback #1: c2 -> c1.
	rb1, err := s2.Rollback("")
	if err != nil {
		t.Fatalf("Rollback #1: %v", err)
	}
	if rb1.ActiveCycleID != c1.CycleID || len(rb1.PreviousCycleIDs) != 0 {
		t.Fatalf("unexpected rb1: %+v", rb1)
	}
	c2After, err := s2.GetCycle("", c2.CycleID)
	if err != nil || c2After.Status != StatusRolledBack {
		t.Fatalf("c2 status after rollback = (%+v, %v), want rolled_back", c2After, err)
	}
	c1After, err := s2.GetCycle("", c1.CycleID)
	if err != nil || c1After.Status != StatusActive {
		t.Fatalf("c1 status after rollback = (%+v, %v), want active", c1After, err)
	}

	// Rollback #2: c1 -> cleared.
	rb2, err := s2.Rollback("")
	if err != nil {
		t.Fatalf("Rollback #2: %v", err)
	}
	if rb2.ActiveCycleID != "" || len(rb2.Neurons) != 0 {
		t.Fatalf("expected cleared active profile, got %+v", rb2)
	}
	if act, err := s2.GetActive(""); err != nil || act != nil {
		t.Fatalf("GetActive after full rollback = (%+v, %v), want (nil, nil)", act, err)
	}
	if _, err := s2.Rollback(""); !errors.Is(err, ErrNothingToRollback) {
		t.Fatalf("Rollback #3 err = %v, want ErrNothingToRollback", err)
	}

	// Activate c1 again, then ResetFastMemory.
	if _, err := s2.Activate("", c1.CycleID, false); err != nil {
		t.Fatalf("re-activate c1: %v", err)
	}
	resetProf, err := s2.ResetFastMemory("", "slow LoRA weights consolidated")
	if err != nil {
		t.Fatalf("ResetFastMemory: %v", err)
	}
	if resetProf.ActiveCycleID != "" || len(resetProf.Neurons) != 0 {
		t.Fatalf("ResetFastMemory did not clear active steering: %+v", resetProf)
	}
	if resetProf.ResetReason != "slow LoRA weights consolidated" {
		t.Fatalf("ResetReason = %q", resetProf.ResetReason)
	}
	if len(resetProf.PreviousCycleIDs) != 1 || resetProf.PreviousCycleIDs[0] != c1.CycleID {
		t.Fatalf("ResetFastMemory did not preserve history: %v", resetProf.PreviousCycleIDs)
	}
	if act, err := s2.GetActive(""); err != nil || act != nil {
		t.Fatalf("GetActive after reset = (%+v, %v), want (nil, nil)", act, err)
	}

	// Ensure no leftover temp files exist anywhere under root.
	err = filepath.Walk(root, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if strings.HasPrefix(info.Name(), ".tmp-") {
			t.Errorf("leftover temp file found: %s", path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk root: %v", err)
	}
}

func TestPreviousCycleIDsCappedAt32(t *testing.T) {
	s := newTestStore(t)

	ids := make([]string, 0, 36)
	for i := range 36 {
		c, _, err := s.CreateCycle(CreateCycleRequest{
			Namespace:  "cap-test",
			ModelName:  "llama3:8b",
			BlobDigest: "sha256:cap",
			Neurons:    []api.NeuronPushRequest{makeDenseAdd(1, i, 1.0)},
		})
		if err != nil {
			t.Fatalf("create %d: %v", i, err)
		}
		if _, err := s.Activate("cap-test", c.CycleID, true); err != nil {
			t.Fatalf("activate %d: %v", i, err)
		}
		ids = append(ids, c.CycleID)
	}

	act, err := s.GetActive("cap-test")
	if err != nil || act == nil {
		t.Fatalf("GetActive: (%v, %v)", act, err)
	}
	if len(act.PreviousCycleIDs) != MaxPreviousCycleIDs {
		t.Fatalf("len(PreviousCycleIDs) = %d, want %d", len(act.PreviousCycleIDs), MaxPreviousCycleIDs)
	}
	// Oldest retained should be ids[3], newest retained should be ids[34].
	if act.PreviousCycleIDs[0] != ids[3] || act.PreviousCycleIDs[MaxPreviousCycleIDs-1] != ids[34] {
		t.Fatalf("unexpected window: first=%s last=%s, want first=%s last=%s",
			act.PreviousCycleIDs[0], act.PreviousCycleIDs[MaxPreviousCycleIDs-1], ids[3], ids[34])
	}
}

func TestListActiveAndActiveForModel(t *testing.T) {
	s := newTestStore(t)

	// Namespace "beta" with blob sha256:bbb
	cBeta, _, err := s.CreateCycle(CreateCycleRequest{
		Namespace:  "beta",
		ModelName:  "qwen3:8b",
		BlobDigest: "sha256:bbb",
		Neurons:    []api.NeuronPushRequest{makeDenseAdd(2, 20, 1.0)},
	})
	if err != nil {
		t.Fatalf("create beta: %v", err)
	}
	if _, err := s.Activate("beta", cBeta.CycleID, true); err != nil {
		t.Fatalf("activate beta: %v", err)
	}

	// Namespace "alpha" with blob sha256:aaa
	cAlpha, _, err := s.CreateCycle(CreateCycleRequest{
		Namespace:  "alpha",
		ModelName:  "llama3:8b",
		BlobDigest: "sha256:aaa",
		Neurons:    []api.NeuronPushRequest{makeDenseAdd(1, 10, 1.0)},
	})
	if err != nil {
		t.Fatalf("create alpha: %v", err)
	}
	if _, err := s.Activate("alpha", cAlpha.CycleID, true); err != nil {
		t.Fatalf("activate alpha: %v", err)
	}

	// Namespace "reset-ns" that is reset (should NOT appear in ListActive).
	cReset, _, err := s.CreateCycle(CreateCycleRequest{
		Namespace:  "reset-ns",
		ModelName:  "llama3:8b",
		BlobDigest: "sha256:ccc",
		Neurons:    []api.NeuronPushRequest{makeDenseAdd(3, 30, 1.0)},
	})
	if err != nil {
		t.Fatalf("create reset-ns: %v", err)
	}
	if _, err := s.Activate("reset-ns", cReset.CycleID, true); err != nil {
		t.Fatalf("activate reset-ns: %v", err)
	}
	if _, err := s.ResetFastMemory("reset-ns", "consolidated"); err != nil {
		t.Fatalf("reset reset-ns: %v", err)
	}

	// ListActive sorted by Namespace and excludes reset namespaces.
	all, err := s.ListActive()
	if err != nil {
		t.Fatalf("ListActive: %v", err)
	}
	if len(all) != 2 || all[0].Namespace != "alpha" || all[1].Namespace != "beta" {
		t.Fatalf("unexpected ListActive: %+v", all)
	}

	// Explicit namespace + matching blobDigest => returns profile.
	got, err := s.ActiveForModel("alpha", "llama3:8b", "sha256:aaa")
	if err != nil || got == nil || got.ActiveCycleID != cAlpha.CycleID {
		t.Fatalf("ActiveForModel exact match = (%+v, %v)", got, err)
	}

	// CRITICAL SAFETY: different blobDigest MUST NEVER match even with same namespace & modelName!
	got, err = s.ActiveForModel("alpha", "llama3:8b", "sha256:DIFFERENT")
	if err != nil || got != nil {
		t.Fatalf("ActiveForModel with mismatched blob MUST return nil, got (%+v, %v)", got, err)
	}

	// Empty namespace search by mismatched blobDigest MUST also return nil!
	got, err = s.ActiveForModel("", "llama3:8b", "sha256:DIFFERENT")
	if err != nil || got != nil {
		t.Fatalf("ActiveForModel('', mismatched blob) MUST return nil, got (%+v, %v)", got, err)
	}

	// Empty namespace search by blobDigest finds matching namespace even with aliased model name.
	got, err = s.ActiveForModel("", "qwen3-alias:latest", "sha256:bbb")
	if err != nil || got == nil || got.Namespace != "beta" {
		t.Fatalf("ActiveForModel('', alias, sha256:bbb) = (%+v, %v), want beta", got, err)
	}

	// Empty namespace search by modelName when blobDigest omitted finds matching namespace.
	got, err = s.ActiveForModel("", "llama3:8b", "")
	if err != nil || got == nil || got.Namespace != "alpha" {
		t.Fatalf("ActiveForModel('', llama3:8b, '') = (%+v, %v), want alpha", got, err)
	}

	// Explicit namespace with different modelName when blobDigest omitted => nil.
	got, err = s.ActiveForModel("alpha", "qwen3:8b", "")
	if err != nil || got != nil {
		t.Fatalf("ActiveForModel('alpha', wrong model, '') = (%+v, %v), want nil", got, err)
	}
}

func TestStore_Concurrency(t *testing.T) {
	s := newTestStore(t)

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers*4)

	for w := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			ns := fmt.Sprintf("worker-%d", id)
			c, _, err := s.CreateCycle(CreateCycleRequest{
				Namespace:      ns,
				IdempotencyKey: fmt.Sprintf("key-%d", id),
				ModelName:      "llama3:8b",
				BlobDigest:     fmt.Sprintf("sha256:w%d", id),
				Neurons:        []api.NeuronPushRequest{makeDenseAdd(id, 100+id, 1.0)},
			})
			if err != nil {
				errs <- err
				return
			}
			if _, err := s.RecordAssessment(ns, c.CycleID, samplePassReport()); err != nil {
				errs <- err
				return
			}
			if _, err := s.Activate(ns, c.CycleID, false); err != nil {
				errs <- err
				return
			}
			if _, err := s.ListActive(); err != nil {
				errs <- err
				return
			}
			if _, err := s.ActiveForModel("", "llama3:8b", fmt.Sprintf("sha256:w%d", id)); err != nil {
				errs <- err
				return
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent error: %v", err)
	}

	active, err := s.ListActive()
	if err != nil {
		t.Fatalf("ListActive: %v", err)
	}
	if len(active) != workers {
		t.Fatalf("len(active) = %d, want %d", len(active), workers)
	}
}
