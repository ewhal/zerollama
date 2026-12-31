package sleepsteer

import (
	"errors"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func intPtr(v int) *int           { return &v }
func float32Ptr(v float32) *float32 { return &v }

func makeDenseAdd(layer, n int, raw float32) api.NeuronPushRequest {
	return api.NeuronPushRequest{
		Layer: intPtr(layer),
		N:     intPtr(n),
		Raw:   float32Ptr(raw),
		Mode:  api.NeuronModeAdd,
	}
}

func makeDenseMul(layer, n int, dose float32) api.NeuronPushRequest {
	return api.NeuronPushRequest{
		Layer: intPtr(layer),
		N:     intPtr(n),
		Dose:  float32Ptr(dose),
		Mode:  api.NeuronModeMul,
	}
}

func TestMergeNeuronRequests_Empty(t *testing.T) {
	got, err := MergeNeuronRequests(nil, nil)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if got != nil {
		t.Fatalf("expected nil, got %+v", got)
	}
}

func TestMergeNeuronRequests_PrependsActiveAppendsUser(t *testing.T) {
	active := []api.NeuronPushRequest{
		makeDenseAdd(1, 10, 1.0),
		makeDenseAdd(2, 20, 2.0),
	}
	user := []api.NeuronPushRequest{
		makeDenseAdd(3, 30, 3.0),
	}

	got, err := MergeNeuronRequests(active, user)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("len = %d, want 3", len(got))
	}
	if *got[0].Layer != 1 || *got[1].Layer != 2 || *got[2].Layer != 3 {
		t.Fatalf("unexpected order: %+v", got)
	}

	// Verify deep copy (mutating input does not mutate merged output).
	*active[0].Layer = 99
	if *got[0].Layer != 1 {
		t.Fatalf("merged slice aliased input pointer")
	}
}

func TestMergeNeuronRequests_DropsOverriddenActiveWhenExceedingCap(t *testing.T) {
	// 6 active + 4 user = 10 > 8, with 2 overrides => 4 + 4 = 8 (fits!).
	active := []api.NeuronPushRequest{
		makeDenseAdd(1, 10, 1.0), // overridden by user via Layer/N with empty mode (add)
		{ID: "L2.N20", Raw: float32Ptr(2.0)}, // overridden by user via Layer=2,N=20
		makeDenseAdd(3, 30, 3.0),
		makeDenseAdd(4, 40, 4.0),
		makeDenseAdd(5, 50, 5.0),
		makeDenseAdd(6, 60, 6.0),
	}
	user := []api.NeuronPushRequest{
		{Layer: intPtr(1), N: intPtr(10), Raw: float32Ptr(9.0)}, // Mode omitted => add
		makeDenseAdd(2, 20, 8.0),
		makeDenseAdd(7, 70, 7.0),
		makeDenseAdd(8, 80, 8.0),
	}

	got, err := MergeNeuronRequests(active, user)
	if err != nil {
		t.Fatalf("expected merge to succeed after dropping overridden active entries, got: %v", err)
	}
	if len(got) != api.MaxNeuronPushes {
		t.Fatalf("len = %d, want %d", len(got), api.MaxNeuronPushes)
	}
	// Remaining active entries should be layers 3,4,5,6 followed by user 1,2,7,8.
	wantLayers := []int{3, 4, 5, 6, 1, 2, 7, 8}
	for i, want := range wantLayers {
		if *got[i].Layer != want {
			t.Fatalf("got[%d].Layer = %d, want %d", i, *got[i].Layer, want)
		}
	}
	if *got[4].Raw != 9.0 {
		t.Fatalf("user override value lost: got %v, want 9.0", *got[4].Raw)
	}
}

func TestMergeNeuronRequests_DistinctModeOrExpertNotDropped(t *testing.T) {
	// Active has 6 entries, user has 3 entries = 9 > 8.
	// User touches same layer/n as active[0] with different Mode (mul vs add)
	// and active[1] with different Expert (0 vs nil), so neither is an override => still 9 > 8 => error.
	active := []api.NeuronPushRequest{
		makeDenseAdd(1, 10, 1.0),
		makeDenseAdd(2, 20, 2.0),
		makeDenseAdd(3, 30, 3.0),
		makeDenseAdd(4, 40, 4.0),
		makeDenseAdd(5, 50, 5.0),
		makeDenseAdd(6, 60, 6.0),
	}
	user := []api.NeuronPushRequest{
		makeDenseMul(1, 10, 0.5),
		{Layer: intPtr(2), Expert: intPtr(0), N: intPtr(20), Raw: float32Ptr(1.0), Mode: api.NeuronModeAdd},
		makeDenseAdd(7, 70, 7.0),
	}

	_, err := MergeNeuronRequests(active, user)
	if !errors.Is(err, ErrNeuronLimitExceeded) {
		t.Fatalf("expected ErrNeuronLimitExceeded, got %v", err)
	}
	if !strings.Contains(err.Error(), "exceeds max 8") {
		t.Fatalf("expected clear cap message, got %v", err)
	}
}

func TestMergeNeuronRequests_SharedExpertIDMatchesExplicitExpertShared(t *testing.T) {
	// 6 active + 3 user = 9 > 8, with shared expert override via L1.S.N10 vs Expert=-1 => 8 fits.
	active := []api.NeuronPushRequest{
		{Layer: intPtr(1), Expert: intPtr(api.ExpertShared), N: intPtr(10), Raw: float32Ptr(1.0), Mode: api.NeuronModeAdd},
		makeDenseAdd(2, 20, 2.0),
		makeDenseAdd(3, 30, 3.0),
		makeDenseAdd(4, 40, 4.0),
		makeDenseAdd(5, 50, 5.0),
		makeDenseAdd(6, 60, 6.0),
	}
	user := []api.NeuronPushRequest{
		{ID: "l1.s.n10", Raw: float32Ptr(5.0)},
		makeDenseAdd(7, 70, 7.0),
		makeDenseAdd(8, 80, 8.0),
	}

	got, err := MergeNeuronRequests(active, user)
	if err != nil {
		t.Fatalf("expected shared expert override to deduplicate, got: %v", err)
	}
	if len(got) != api.MaxNeuronPushes {
		t.Fatalf("len = %d, want %d", len(got), api.MaxNeuronPushes)
	}
}

func TestMergeNeuronRequests_StillExceedsAfterDedup(t *testing.T) {
	active := make([]api.NeuronPushRequest, 0, api.MaxNeuronPushes)
	for i := range api.MaxNeuronPushes {
		active = append(active, makeDenseAdd(i, 100+i, 1.0))
	}
	user := []api.NeuronPushRequest{
		makeDenseAdd(0, 100, 2.0), // overrides 1
		makeDenseAdd(20, 200, 1.0),
		makeDenseAdd(21, 201, 1.0),
	}
	// 8 - 1 + 3 = 10 > 8.
	_, err := MergeNeuronRequests(active, user)
	if !errors.Is(err, ErrNeuronLimitExceeded) {
		t.Fatalf("expected ErrNeuronLimitExceeded, got %v", err)
	}
}
