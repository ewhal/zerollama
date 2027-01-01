package server

import (
	"sort"

	"github.com/ollama/ollama/api"
)

// collectSleepSteerStatus returns deterministic summaries for all currently
// active Neural Sleep Steering namespaces (ActiveCycleID != ""). Cleared or
// reset profiles are omitted; returns nil when no namespaces are active or the
// store is unavailable.
func (s *Server) collectSleepSteerStatus() []api.SleepSteerProfileStatus {
	if s == nil {
		return nil
	}
	store, err := s.sleepSteerStore()
	if err != nil || store == nil {
		return nil
	}
	profiles, err := store.ListActive()
	if err != nil || len(profiles) == 0 {
		return nil
	}
	out := make([]api.SleepSteerProfileStatus, 0, len(profiles))
	for _, p := range profiles {
		if p == nil || p.ActiveCycleID == "" {
			continue
		}
		out = append(out, api.SleepSteerProfileStatus{
			Namespace:     p.Namespace,
			ActiveCycleID: p.ActiveCycleID,
			ModelName:     p.ModelName,
			BlobDigest:    p.BlobDigest,
			NeuronCount:   len(p.Neurons),
			RollbackDepth: len(p.PreviousCycleIDs),
			Forced:        p.Forced,
			ActivatedAt:   p.ActivatedAt,
		})
	}
	if len(out) == 0 {
		return nil
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Namespace < out[j].Namespace
	})
	return out
}
