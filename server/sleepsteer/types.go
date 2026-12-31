// Package sleepsteer implements durable storage, assessment gating, and request
// merging for Neural Sleep Steering — fast-memory continual behavioral
// consolidation built on Zerollama's api.NeuronPushRequest primitives.
package sleepsteer

import (
	"errors"
	"time"

	"github.com/ollama/ollama/api"
)

// CycleStatus represents the lifecycle state of a sleep-steering consolidation cycle.
type CycleStatus string

const (
	StatusCandidate  CycleStatus = "candidate"
	StatusAssessed   CycleStatus = "assessed"
	StatusActive     CycleStatus = "active"
	StatusRolledBack CycleStatus = "rolled_back"
	StatusFailed     CycleStatus = "failed"
)

// DefaultNamespace is used when a request or lookup specifies an empty namespace.
const DefaultNamespace = "default"

// MaxPreviousCycleIDs caps the rollback history retained in an ActiveProfile.
const MaxPreviousCycleIDs = 32

// Sentinel errors returned by package sleepsteer.
var (
	ErrNotFound            = errors.New("sleepsteer: not found")
	ErrInvalidNamespace    = errors.New("sleepsteer: invalid namespace")
	ErrInvalidCycleID      = errors.New("sleepsteer: invalid cycle id")
	ErrInvalidRequest      = errors.New("sleepsteer: invalid request")
	ErrIdempotencyConflict = errors.New("sleepsteer: idempotency conflict")
	ErrAssessmentRequired  = errors.New("sleepsteer: cycle has not been assessed")
	ErrAssessmentFailed    = errors.New("sleepsteer: cycle assessment failed")
	ErrNothingToRollback   = errors.New("sleepsteer: nothing to rollback")
	ErrNeuronLimitExceeded = errors.New("sleepsteer: neuron push limit exceeded")
)

// ModelFingerprint captures the tensor shape identity of a GGUF model.
type ModelFingerprint struct {
	Architecture      string `json:"architecture,omitempty"`
	BlockCount        int    `json:"block_count,omitempty"`
	EmbeddingLength   int    `json:"embedding_length,omitempty"`
	FeedForwardLength int    `json:"feed_forward_length,omitempty"`
}

// ProbeScore records baseline vs. candidate performance on a single evaluation probe.
type ProbeScore struct {
	Name      string  `json:"name"`
	Baseline  float64 `json:"baseline"`
	Candidate float64 `json:"candidate"`
	Delta     float64 `json:"delta"`
	HeldOut   bool    `json:"held_out,omitempty"`
	Details   string  `json:"details,omitempty"`
}

// AssessmentGate defines acceptance thresholds for promoting a candidate cycle.
type AssessmentGate struct {
	MinTargetGain    float64 `json:"min_target_gain"`
	MaxRetentionDrop float64 `json:"max_retention_drop"`
	MinHeldOut       int     `json:"min_held_out,omitempty"`
}

// DefaultAssessmentGate returns the default promotion gate thresholds.
func DefaultAssessmentGate() AssessmentGate {
	return AssessmentGate{
		MinTargetGain:    0.05,
		MaxRetentionDrop: 0.05,
		MinHeldOut:       0,
	}
}

// AssessmentReport summarizes target gain and retention evaluation for a cycle.
type AssessmentReport struct {
	Passed                 bool           `json:"passed"`
	Reasons                []string       `json:"reasons,omitempty"`
	TargetBaselineMean     float64        `json:"target_baseline_mean"`
	TargetCandidateMean    float64        `json:"target_candidate_mean"`
	TargetGain             float64        `json:"target_gain"`
	RetentionBaselineMean  float64        `json:"retention_baseline_mean"`
	RetentionCandidateMean float64        `json:"retention_candidate_mean"`
	RetentionDrop          float64        `json:"retention_drop"`
	HeldOutCount           int            `json:"held_out_count"`
	TargetProbes           []ProbeScore   `json:"target_probes,omitempty"`
	RetentionProbes        []ProbeScore   `json:"retention_probes,omitempty"`
	Gate                   AssessmentGate `json:"gate"`
	AssessedAt             time.Time      `json:"assessed_at"`
}

// Cycle is a versioned, persisted candidate or active steering profile.
type Cycle struct {
	CycleID        string                  `json:"cycle_id"`
	Namespace      string                  `json:"namespace"`
	IdempotencyKey string                  `json:"idempotency_key,omitempty"`
	ParentCycleID  string                  `json:"parent_cycle_id,omitempty"`
	ModelName      string                  `json:"model_name"`
	BlobDigest     string                  `json:"blob_digest,omitempty"`
	Fingerprint    ModelFingerprint        `json:"fingerprint,omitempty"`
	Status         CycleStatus             `json:"status"`
	Source         string                  `json:"source,omitempty"`
	Notes          string                  `json:"notes,omitempty"`
	Neurons        []api.NeuronPushRequest `json:"neurons"`
	CreatedAt      time.Time               `json:"created_at"`
	UpdatedAt      time.Time               `json:"updated_at"`
	Assessment     *AssessmentReport       `json:"assessment,omitempty"`
}

// ActiveProfile tracks the currently active steering vectors and rollback stack
// for a namespace.
type ActiveProfile struct {
	Namespace        string                  `json:"namespace"`
	ActiveCycleID    string                  `json:"active_cycle_id,omitempty"`
	ModelName        string                  `json:"model_name,omitempty"`
	BlobDigest       string                  `json:"blob_digest,omitempty"`
	Fingerprint      ModelFingerprint        `json:"fingerprint,omitempty"`
	Neurons          []api.NeuronPushRequest `json:"neurons,omitempty"`
	PreviousCycleIDs []string                `json:"previous_cycle_ids,omitempty"`
	ActivatedAt      time.Time               `json:"activated_at,omitempty"`
	Forced           bool                    `json:"forced,omitempty"`
	ResetReason      string                  `json:"reset_reason,omitempty"`
}

// CreateCycleRequest is the input payload for creating a new steering cycle.
type CreateCycleRequest struct {
	Namespace      string                  `json:"namespace,omitempty"`
	IdempotencyKey string                  `json:"idempotency_key,omitempty"`
	ParentCycleID  string                  `json:"parent_cycle_id,omitempty"`
	ModelName      string                  `json:"model_name"`
	BlobDigest     string                  `json:"blob_digest,omitempty"`
	Fingerprint    ModelFingerprint        `json:"fingerprint,omitempty"`
	Source         string                  `json:"source,omitempty"`
	Notes          string                  `json:"notes,omitempty"`
	Neurons        []api.NeuronPushRequest `json:"neurons"`
}

func cloneIntPtr(p *int) *int {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneFloat32Ptr(p *float32) *float32 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneNeuronRequest(r api.NeuronPushRequest) api.NeuronPushRequest {
	return api.NeuronPushRequest{
		Layer:    cloneIntPtr(r.Layer),
		Expert:   cloneIntPtr(r.Expert),
		N:        cloneIntPtr(r.N),
		Raw:      cloneFloat32Ptr(r.Raw),
		ID:       r.ID,
		Mode:     r.Mode,
		Dose:     cloneFloat32Ptr(r.Dose),
		DoseUnit: r.DoseUnit,
	}
}

func cloneNeuronRequests(reqs []api.NeuronPushRequest) []api.NeuronPushRequest {
	if reqs == nil {
		return nil
	}
	out := make([]api.NeuronPushRequest, len(reqs))
	for i := range reqs {
		out[i] = cloneNeuronRequest(reqs[i])
	}
	return out
}

func cloneAssessmentReport(r *AssessmentReport) *AssessmentReport {
	if r == nil {
		return nil
	}
	cp := *r
	if r.Reasons != nil {
		cp.Reasons = append([]string(nil), r.Reasons...)
	}
	if r.TargetProbes != nil {
		cp.TargetProbes = append([]ProbeScore(nil), r.TargetProbes...)
	}
	if r.RetentionProbes != nil {
		cp.RetentionProbes = append([]ProbeScore(nil), r.RetentionProbes...)
	}
	return &cp
}

func cloneCycle(c *Cycle) *Cycle {
	if c == nil {
		return nil
	}
	cp := *c
	cp.Neurons = cloneNeuronRequests(c.Neurons)
	cp.Assessment = cloneAssessmentReport(c.Assessment)
	return &cp
}

func cloneActiveProfile(p *ActiveProfile) *ActiveProfile {
	if p == nil {
		return nil
	}
	cp := *p
	cp.Neurons = cloneNeuronRequests(p.Neurons)
	if p.PreviousCycleIDs != nil {
		cp.PreviousCycleIDs = append([]string(nil), p.PreviousCycleIDs...)
	}
	return &cp
}
