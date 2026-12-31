package sleepsteer

import (
	"math"
	"strings"
	"testing"
)

func TestDefaultAssessmentGate(t *testing.T) {
	g := DefaultAssessmentGate()
	if g.MinTargetGain != 0.05 {
		t.Fatalf("MinTargetGain = %v, want 0.05", g.MinTargetGain)
	}
	if g.MaxRetentionDrop != 0.05 {
		t.Fatalf("MaxRetentionDrop = %v, want 0.05", g.MaxRetentionDrop)
	}
	if g.MinHeldOut != 0 {
		t.Fatalf("MinHeldOut = %v, want 0", g.MinHeldOut)
	}
}

func TestEvaluateAssessment_PassAndDeltaCalculation(t *testing.T) {
	target := []ProbeScore{
		{Name: "t1", Baseline: 0.50, Candidate: 0.70, HeldOut: false},
		{Name: "t2", Baseline: 0.60, Candidate: 0.80, HeldOut: true},
	}
	retention := []ProbeScore{
		{Name: "r1", Baseline: 0.90, Candidate: 0.88},
		{Name: "r2", Baseline: 0.80, Candidate: 0.78},
	}
	gate := AssessmentGate{
		MinTargetGain:    0.15,
		MaxRetentionDrop: 0.05,
		MinHeldOut:       1,
	}

	rep := EvaluateAssessment(target, retention, gate)
	if !rep.Passed {
		t.Fatalf("expected pass, got reasons: %v", rep.Reasons)
	}
	if len(rep.Reasons) != 0 {
		t.Fatalf("expected no reasons, got %v", rep.Reasons)
	}
	if rep.AssessedAt.IsZero() {
		t.Fatalf("expected non-zero AssessedAt")
	}
	if rep.HeldOutCount != 1 {
		t.Fatalf("HeldOutCount = %d, want 1", rep.HeldOutCount)
	}
	if math.Abs(rep.TargetBaselineMean-0.55) > 1e-9 {
		t.Fatalf("TargetBaselineMean = %v, want 0.55", rep.TargetBaselineMean)
	}
	if math.Abs(rep.TargetCandidateMean-0.75) > 1e-9 {
		t.Fatalf("TargetCandidateMean = %v, want 0.75", rep.TargetCandidateMean)
	}
	if math.Abs(rep.TargetGain-0.20) > 1e-9 {
		t.Fatalf("TargetGain = %v, want 0.20", rep.TargetGain)
	}
	if math.Abs(rep.TargetProbes[0].Delta-0.20) > 1e-9 || math.Abs(rep.TargetProbes[1].Delta-0.20) > 1e-9 {
		t.Fatalf("unexpected target deltas: %+v", rep.TargetProbes)
	}
	if math.Abs(rep.RetentionBaselineMean-0.85) > 1e-9 {
		t.Fatalf("RetentionBaselineMean = %v, want 0.85", rep.RetentionBaselineMean)
	}
	if math.Abs(rep.RetentionCandidateMean-0.83) > 1e-9 {
		t.Fatalf("RetentionCandidateMean = %v, want 0.83", rep.RetentionCandidateMean)
	}
	if math.Abs(rep.RetentionDrop-0.02) > 1e-9 {
		t.Fatalf("RetentionDrop = %v, want 0.02", rep.RetentionDrop)
	}
	if math.Abs(rep.RetentionProbes[0].Delta-(-0.02)) > 1e-9 {
		t.Fatalf("retention delta = %v, want -0.02", rep.RetentionProbes[0].Delta)
	}
	// Ensure caller slice was not mutated.
	if target[0].Delta != 0 {
		t.Fatalf("EvaluateAssessment mutated caller slice: %+v", target[0])
	}
}

func TestEvaluateAssessment_RetentionImprovementClampedToZero(t *testing.T) {
	target := []ProbeScore{{Name: "t1", Baseline: 0.40, Candidate: 0.60}}
	retention := []ProbeScore{{Name: "r1", Baseline: 0.80, Candidate: 0.90}}

	rep := EvaluateAssessment(target, retention, DefaultAssessmentGate())
	if !rep.Passed {
		t.Fatalf("expected pass, got reasons: %v", rep.Reasons)
	}
	if rep.RetentionDrop != 0 {
		t.Fatalf("RetentionDrop = %v, want 0 when candidate improves retention", rep.RetentionDrop)
	}
	if math.Abs(rep.RetentionProbes[0].Delta-0.10) > 1e-9 {
		t.Fatalf("retention delta = %v, want 0.10", rep.RetentionProbes[0].Delta)
	}
}

func TestEvaluateAssessment_ExactBoundaryThresholdsPass(t *testing.T) {
	// 0.85 - 0.80 = 0.04999999999999993 and 0.90 - 0.85 = 0.050000000000000044 in IEEE-754.
	target := []ProbeScore{{Name: "t1", Baseline: 0.80, Candidate: 0.85}}
	retention := []ProbeScore{{Name: "r1", Baseline: 0.90, Candidate: 0.85}}

	rep := EvaluateAssessment(target, retention, DefaultAssessmentGate())
	if !rep.Passed {
		t.Fatalf("exact boundary should pass, got reasons: %v", rep.Reasons)
	}
}

func TestEvaluateAssessment_GateFailures(t *testing.T) {
	t.Run("no target probes", func(t *testing.T) {
		rep := EvaluateAssessment(nil, nil, DefaultAssessmentGate())
		if rep.Passed {
			t.Fatalf("expected fail with empty target probes")
		}
		if len(rep.Reasons) == 0 || !strings.Contains(rep.Reasons[0], "no target probes") {
			t.Fatalf("unexpected reasons: %v", rep.Reasons)
		}
	})

	t.Run("target gain below min", func(t *testing.T) {
		target := []ProbeScore{{Name: "t1", Baseline: 0.50, Candidate: 0.52}}
		rep := EvaluateAssessment(target, nil, DefaultAssessmentGate())
		if rep.Passed {
			t.Fatalf("expected fail for insufficient target gain")
		}
		if !containsSubstring(rep.Reasons, "target gain") {
			t.Fatalf("expected target gain reason, got %v", rep.Reasons)
		}
	})

	t.Run("retention drop exceeds max", func(t *testing.T) {
		target := []ProbeScore{{Name: "t1", Baseline: 0.50, Candidate: 0.70}}
		retention := []ProbeScore{{Name: "r1", Baseline: 0.90, Candidate: 0.80}}
		rep := EvaluateAssessment(target, retention, DefaultAssessmentGate())
		if rep.Passed {
			t.Fatalf("expected fail for excessive retention drop")
		}
		if !containsSubstring(rep.Reasons, "retention drop") {
			t.Fatalf("expected retention drop reason, got %v", rep.Reasons)
		}
	})

	t.Run("held-out count below min", func(t *testing.T) {
		target := []ProbeScore{
			{Name: "t1", Baseline: 0.50, Candidate: 0.70, HeldOut: false},
			{Name: "t2", Baseline: 0.50, Candidate: 0.70, HeldOut: true},
		}
		gate := AssessmentGate{MinTargetGain: 0.05, MaxRetentionDrop: 0.05, MinHeldOut: 2}
		rep := EvaluateAssessment(target, nil, gate)
		if rep.Passed {
			t.Fatalf("expected fail when held-out count < MinHeldOut")
		}
		if rep.HeldOutCount != 1 {
			t.Fatalf("HeldOutCount = %d, want 1", rep.HeldOutCount)
		}
		if !containsSubstring(rep.Reasons, "held-out") {
			t.Fatalf("expected held-out reason, got %v", rep.Reasons)
		}
	})
}

func TestEvaluateAssessment_RejectsNaNAndInf(t *testing.T) {
	cases := []struct {
		name      string
		target    []ProbeScore
		retention []ProbeScore
		gate      AssessmentGate
	}{
		{
			name:   "target baseline NaN",
			target: []ProbeScore{{Name: "t1", Baseline: math.NaN(), Candidate: 0.9}},
			gate:   DefaultAssessmentGate(),
		},
		{
			name:   "target candidate +Inf",
			target: []ProbeScore{{Name: "t1", Baseline: 0.5, Candidate: math.Inf(1)}},
			gate:   DefaultAssessmentGate(),
		},
		{
			name:      "retention candidate -Inf",
			target:    []ProbeScore{{Name: "t1", Baseline: 0.5, Candidate: 0.8}},
			retention: []ProbeScore{{Name: "r1", Baseline: 0.9, Candidate: math.Inf(-1)}},
			gate:      DefaultAssessmentGate(),
		},
		{
			name:   "gate NaN",
			target: []ProbeScore{{Name: "t1", Baseline: 0.5, Candidate: 0.8}},
			gate:   AssessmentGate{MinTargetGain: math.NaN(), MaxRetentionDrop: 0.05},
		},
		{
			name:   "gate Inf",
			target: []ProbeScore{{Name: "t1", Baseline: 0.5, Candidate: 0.8}},
			gate:   AssessmentGate{MinTargetGain: 0.05, MaxRetentionDrop: math.Inf(1)},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := EvaluateAssessment(tc.target, tc.retention, tc.gate)
			if rep.Passed {
				t.Fatalf("expected Passed=false for %s", tc.name)
			}
			if len(rep.Reasons) == 0 {
				t.Fatalf("expected at least one reason for %s", tc.name)
			}
			if math.IsNaN(rep.TargetGain) || math.IsInf(rep.TargetGain, 0) {
				t.Fatalf("TargetGain should be finite, got %v", rep.TargetGain)
			}
			if math.IsNaN(rep.RetentionDrop) || math.IsInf(rep.RetentionDrop, 0) {
				t.Fatalf("RetentionDrop should be finite, got %v", rep.RetentionDrop)
			}
		})
	}
}

func containsSubstring(items []string, sub string) bool {
	for _, s := range items {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
