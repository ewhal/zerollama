package sleepsteer

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
)

type neuronOverrideKey struct {
	hasAddr   bool
	layer     int
	hasExpert bool
	expert    int
	n         int
	id        string
	mode      string
}

func makeNeuronOverrideKey(req api.NeuronPushRequest) neuronOverrideKey {
	mode := strings.TrimSpace(strings.ToLower(req.Mode))
	if mode == "" {
		mode = api.NeuronModeAdd
	}

	id := strings.TrimSpace(req.ID)
	if id != "" {
		if layer, expert, n, err := api.ParseNeuronAddress(id); err == nil {
			k := neuronOverrideKey{
				hasAddr: true,
				layer:   layer,
				n:       n,
				id:      api.FormatNeuronAddress(layer, expert, n),
				mode:    mode,
			}
			if expert != nil {
				k.hasExpert = true
				k.expert = *expert
			}
			return k
		}
		return neuronOverrideKey{
			id:   strings.ToUpper(id),
			mode: mode,
		}
	}

	if req.Layer != nil && req.N != nil {
		k := neuronOverrideKey{
			hasAddr: true,
			layer:   *req.Layer,
			n:       *req.N,
			id:      api.FormatNeuronAddress(*req.Layer, req.Expert, *req.N),
			mode:    mode,
		}
		if req.Expert != nil {
			k.hasExpert = true
			k.expert = *req.Expert
		}
		return k
	}

	k := neuronOverrideKey{mode: mode}
	if req.Layer != nil {
		k.layer = *req.Layer
	}
	if req.Expert != nil {
		k.hasExpert = true
		k.expert = *req.Expert
	}
	if req.N != nil {
		k.n = *req.N
	}
	return k
}

// MergeNeuronRequests combines active sleep-steering requests with per-request
// user neuron requests. Active entries are prepended and user entries appended.
//
// If len(active) + len(user) exceeds api.MaxNeuronPushes, active entries whose
// channel/mode (Layer, Expert, N, ID, Mode) are explicitly overridden by a user
// entry are dropped before enforcing api.MaxNeuronPushes. If the combined slice
// still exceeds api.MaxNeuronPushes, ErrNeuronLimitExceeded is returned.
func MergeNeuronRequests(active, user []api.NeuronPushRequest) ([]api.NeuronPushRequest, error) {
	if len(active) == 0 && len(user) == 0 {
		return nil, nil
	}

	if len(active)+len(user) <= api.MaxNeuronPushes {
		out := make([]api.NeuronPushRequest, 0, len(active)+len(user))
		for _, r := range active {
			out = append(out, cloneNeuronRequest(r))
		}
		for _, r := range user {
			out = append(out, cloneNeuronRequest(r))
		}
		return out, nil
	}

	userKeys := make(map[neuronOverrideKey]struct{}, len(user))
	for _, r := range user {
		userKeys[makeNeuronOverrideKey(r)] = struct{}{}
	}

	filteredActive := make([]api.NeuronPushRequest, 0, len(active))
	for _, r := range active {
		if _, overridden := userKeys[makeNeuronOverrideKey(r)]; overridden {
			continue
		}
		filteredActive = append(filteredActive, cloneNeuronRequest(r))
	}

	total := len(filteredActive) + len(user)
	if total > api.MaxNeuronPushes {
		return nil, fmt.Errorf(
			"%w: active (%d, %d after dropping user overrides) + user (%d) = %d exceeds max %d",
			ErrNeuronLimitExceeded, len(active), len(filteredActive), len(user), total, api.MaxNeuronPushes,
		)
	}

	out := make([]api.NeuronPushRequest, 0, total)
	out = append(out, filteredActive...)
	for _, r := range user {
		out = append(out, cloneNeuronRequest(r))
	}
	return out, nil
}
