package server

// Assessment files are immutable, operator-imported lab evidence. Status exposes
// their bindings, not activation permission: a future promotion must rehash the
// actual adapter/GGUF and verify the serving registry again.
import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
)

type sleepAssessmentSummary struct {
	Status                  string          `json:"status"`
	Digest                  string          `json:"digest,omitempty"`
	FixtureHash             string          `json:"fixture_hash,omitempty"`
	Gate                    json.RawMessage `json:"gate,omitempty"`
	Error                   string          `json:"error,omitempty"`
	Activation              string          `json:"activation"`
	ArtifactRecheckRequired bool            `json:"artifact_recheck_required"`
}

func readSleepAssessment(dir string, c *sleepCycle) *sleepAssessmentSummary {
	summary := &sleepAssessmentSummary{Status: "invalid", Activation: "not_activated", ArtifactRecheckRequired: true}
	f, err := os.Open(filepath.Join(dir, "assessment.json"))
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		summary.Error = "assessment is unreadable"
		return summary
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, (4<<20)+1))
	if err != nil || len(raw) > 4<<20 {
		summary.Error = "assessment exceeds size limit or cannot be read"
		return summary
	}
	hash := sha256.Sum256(raw)
	summary.Digest = hex.EncodeToString(hash[:])
	var evidence struct {
		Version             int             `json:"version"`
		CycleID             string          `json:"cycle_id"`
		Namespace           string          `json:"namespace"`
		RequestHash         string          `json:"request_hash"`
		OutcomeSHA256       string          `json:"outcome_sha256"`
		AdapterDigest       string          `json:"adapter_digest"`
		GGUFDigest          string          `json:"gguf_digest"`
		FixtureHash         string          `json:"fixture_hash"`
		ParentCycle         string          `json:"parent_cycle"`
		ParentOutcomeSHA256 string          `json:"parent_outcome_sha256"`
		Status              string          `json:"status"`
		Activation          string          `json:"activation"`
		Gate                json.RawMessage `json:"gate"`
	}
	if json.Unmarshal(raw, &evidence) != nil || evidence.Version != 1 {
		summary.Error = "invalid assessment format"
		return summary
	}
	var gate struct {
		Passed      *bool  `json:"passed"`
		FixtureHash string `json:"fixture_hash"`
	}
	if json.Unmarshal(evidence.Gate, &gate) != nil || gate.Passed == nil || evidence.FixtureHash == "" || gate.FixtureHash != evidence.FixtureHash || evidence.Activation != "not_activated" {
		summary.Error = "invalid assessment gate"
		return summary
	}
	expected := "rejected"
	if *gate.Passed {
		expected = "passed"
	}
	if evidence.Status != expected {
		summary.Error = "assessment status disagrees with gate"
		return summary
	}
	outcome, err := os.ReadFile(filepath.Join(dir, "outcome.json"))
	if err != nil {
		summary.Status = "stale"
		summary.Error = "candidate outcome unavailable"
		return summary
	}
	outcomeHash := sha256.Sum256(outcome)
	var result struct {
		Status        string `json:"status"`
		CycleID       string `json:"cycle_id"`
		AdapterDigest string `json:"adapter_digest"`
		GGUFDigest    string `json:"gguf_digest"`
	}
	validOutcome := json.Unmarshal(outcome, &result) == nil && result.Status == "ok" && result.CycleID == c.ID
	matchingCycle := c.State == "candidate" && evidence.CycleID == c.ID &&
		evidence.Namespace == c.Request.Namespace && evidence.RequestHash == c.RequestHash &&
		evidence.ParentCycle == c.Request.ParentCycle
	matchingArtifacts := evidence.OutcomeSHA256 == hex.EncodeToString(outcomeHash[:]) &&
		evidence.AdapterDigest != "" && evidence.AdapterDigest == result.AdapterDigest &&
		evidence.GGUFDigest != "" && evidence.GGUFDigest == result.GGUFDigest
	if !validOutcome || !matchingCycle || !matchingArtifacts {
		summary.Status = "stale"
		summary.Error = "assessment no longer matches cycle or outcome"
		return summary
	}
	if evidence.ParentCycle != "" {
		if !validSleepID(evidence.ParentCycle) {
			summary.Status = "stale"
			summary.Error = "invalid assessment parent"
			return summary
		}
		parent, err := os.ReadFile(filepath.Join(filepath.Dir(dir), evidence.ParentCycle, "outcome.json"))
		digest := sha256.Sum256(parent)
		if err != nil || evidence.ParentOutcomeSHA256 != hex.EncodeToString(digest[:]) {
			summary.Status = "stale"
			summary.Error = "parent outcome changed since assessment"
			return summary
		}
	}
	summary.Status = evidence.Status
	summary.FixtureHash = evidence.FixtureHash
	summary.Gate = evidence.Gate
	return summary
}
