package sleepsteer

import (
	"fmt"
	"math"
	"time"
)

const assessmentFloatEps = 1e-12

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

// EvaluateAssessment evaluates candidate steering probes against baseline scores
// using gate thresholds.
//
// For every valid probe, Delta is computed as Candidate - Baseline.
// TargetGain is TargetCandidateMean - TargetBaselineMean.
// RetentionDrop is clamped at 0 when the candidate improves retention:
//
//	RetentionDrop = max(0, RetentionBaselineMean - RetentionCandidateMean)
//
// Any non-finite score (NaN or +/-Inf) in probes or gate thresholds causes
// Passed to be false with a descriptive reason; aggregate means for a group
// containing non-finite scores are left at 0 so the report remains JSON-safe.
func EvaluateAssessment(targetProbes, retentionProbes []ProbeScore, gate AssessmentGate) AssessmentReport {
	report := AssessmentReport{
		Gate:       gate,
		AssessedAt: time.Now().UTC(),
	}

	if !isFinite(gate.MinTargetGain) {
		report.Reasons = append(report.Reasons, "gate min_target_gain must be finite")
	}
	if !isFinite(gate.MaxRetentionDrop) {
		report.Reasons = append(report.Reasons, "gate max_retention_drop must be finite")
	}
	if gate.MinHeldOut < 0 {
		report.Reasons = append(report.Reasons, fmt.Sprintf("gate min_held_out %d must be non-negative", gate.MinHeldOut))
	}

	targetValid := true
	if len(targetProbes) == 0 {
		report.Reasons = append(report.Reasons, "no target probes provided")
	} else {
		report.TargetProbes = make([]ProbeScore, len(targetProbes))
		var baseSum, candSum float64
		for i, p := range targetProbes {
			cp := p
			if p.HeldOut {
				report.HeldOutCount++
			}
			if !isFinite(p.Baseline) || !isFinite(p.Candidate) {
				targetValid = false
				cp.Delta = 0
				report.Reasons = append(report.Reasons, fmt.Sprintf("target probe %q (index %d) has non-finite score", p.Name, i))
			} else {
				cp.Delta = p.Candidate - p.Baseline
				baseSum += p.Baseline
				candSum += p.Candidate
			}
			report.TargetProbes[i] = cp
		}
		if targetValid {
			n := float64(len(targetProbes))
			report.TargetBaselineMean = baseSum / n
			report.TargetCandidateMean = candSum / n
			report.TargetGain = report.TargetCandidateMean - report.TargetBaselineMean
			if isFinite(gate.MinTargetGain) && report.TargetGain+assessmentFloatEps < gate.MinTargetGain {
				report.Reasons = append(report.Reasons,
					fmt.Sprintf("target gain %.4f is below minimum %.4f", report.TargetGain, gate.MinTargetGain))
			}
		}
	}

	if len(retentionProbes) > 0 {
		retentionValid := true
		report.RetentionProbes = make([]ProbeScore, len(retentionProbes))
		var baseSum, candSum float64
		for i, p := range retentionProbes {
			cp := p
			if !isFinite(p.Baseline) || !isFinite(p.Candidate) {
				retentionValid = false
				cp.Delta = 0
				report.Reasons = append(report.Reasons, fmt.Sprintf("retention probe %q (index %d) has non-finite score", p.Name, i))
			} else {
				cp.Delta = p.Candidate - p.Baseline
				baseSum += p.Baseline
				candSum += p.Candidate
			}
			report.RetentionProbes[i] = cp
		}
		if retentionValid {
			n := float64(len(retentionProbes))
			report.RetentionBaselineMean = baseSum / n
			report.RetentionCandidateMean = candSum / n
			drop := report.RetentionBaselineMean - report.RetentionCandidateMean
			if drop < 0 {
				drop = 0
			}
			report.RetentionDrop = drop
			if isFinite(gate.MaxRetentionDrop) && report.RetentionDrop-assessmentFloatEps > gate.MaxRetentionDrop {
				report.Reasons = append(report.Reasons,
					fmt.Sprintf("retention drop %.4f exceeds maximum %.4f", report.RetentionDrop, gate.MaxRetentionDrop))
			}
		}
	}

	if gate.MinHeldOut > 0 && report.HeldOutCount < gate.MinHeldOut {
		report.Reasons = append(report.Reasons,
			fmt.Sprintf("held-out target probe count %d is below minimum %d", report.HeldOutCount, gate.MinHeldOut))
	}

	report.Passed = len(report.Reasons) == 0
	return report
}

func validateReportFinite(r AssessmentReport) error {
	check := func(name string, v float64) error {
		if !isFinite(v) {
			return fmt.Errorf("%w: assessment %s must be finite", ErrInvalidRequest, name)
		}
		return nil
	}
	for _, kv := range []struct {
		name string
		val  float64
	}{
		{"target_baseline_mean", r.TargetBaselineMean},
		{"target_candidate_mean", r.TargetCandidateMean},
		{"target_gain", r.TargetGain},
		{"retention_baseline_mean", r.RetentionBaselineMean},
		{"retention_candidate_mean", r.RetentionCandidateMean},
		{"retention_drop", r.RetentionDrop},
		{"gate.min_target_gain", r.Gate.MinTargetGain},
		{"gate.max_retention_drop", r.Gate.MaxRetentionDrop},
	} {
		if err := check(kv.name, kv.val); err != nil {
			return err
		}
	}
	for i, p := range r.TargetProbes {
		if !isFinite(p.Baseline) || !isFinite(p.Candidate) || !isFinite(p.Delta) {
			return fmt.Errorf("%w: target_probes[%d] contains non-finite score", ErrInvalidRequest, i)
		}
	}
	for i, p := range r.RetentionProbes {
		if !isFinite(p.Baseline) || !isFinite(p.Candidate) || !isFinite(p.Delta) {
			return fmt.Errorf("%w: retention_probes[%d] contains non-finite score", ErrInvalidRequest, i)
		}
	}
	return nil
}
