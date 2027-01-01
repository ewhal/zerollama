package llm

import (
	"fmt"

	"github.com/ollama/ollama/api"
	ggmlbackend "github.com/ollama/ollama/ml/backend/ggml"
)

// maxNeuronMulMoESlots mirrors llama_neuron_steer::MUL_MOE_SLOTS in llama.cpp.
const maxNeuronMulMoESlots = 8

// attachNeuronResiduals fills NeuronResiduals / NeuronExpertResiduals /
// NeuronMulDense / NeuronMulMoE / NeuronSteerHash from resolved pushes.
// Used on the legacy runner and llama-server paths only.
func attachNeuronResiduals(req *CompletionRequest, modelPath string) error {
	if req == nil || req.Options == nil {
		return nil
	}
	if req.Options.CalibrateResidual {
		return fmt.Errorf("calibrate_residual requires the Go engine; dose_unit residual is unavailable on this runner")
	}
	if len(req.Options.ResolvedNeurons) == 0 {
		return nil
	}

	var addPushes []ggmlbackend.ResidualPush
	var mulDensePushes []api.NeuronPush
	var mulMoEPushes []api.NeuronPush

	for _, p := range req.Options.ResolvedNeurons {
		if p.IsMul() {
			if p.Raw == 1 {
				continue
			}
			if p.Expert == nil {
				mulDensePushes = append(mulDensePushes, p)
			} else {
				mulMoEPushes = append(mulMoEPushes, p)
			}
			continue
		}
		if p.Raw == 0 {
			continue
		}
		addPushes = append(addPushes, ggmlbackend.ResidualPush{Layer: p.Layer, Expert: p.Expert, N: p.N, Raw: p.Raw})
	}

	if len(addPushes) == 0 && len(mulDensePushes) == 0 && len(mulMoEPushes) == 0 {
		return nil
	}

	if len(addPushes) > 0 {
		dense, err := ggmlbackend.SumResidualVectors(modelPath, addPushes)
		if err != nil {
			return fmt.Errorf("neuron residuals: %w", err)
		}
		expert, err := ggmlbackend.SumExpertResidualVectors(modelPath, addPushes)
		if err != nil {
			return fmt.Errorf("neuron expert residuals: %w", err)
		}
		if len(dense) > 0 {
			req.NeuronResiduals = dense
		}
		if len(expert) > 0 {
			req.NeuronExpertResiduals = expert
		}
	}

	if len(mulDensePushes) > 0 {
		mulDense, err := buildNeuronMulDense(modelPath, mulDensePushes)
		if err != nil {
			return fmt.Errorf("neuron mul dense: %w", err)
		}
		if len(mulDense) > 0 {
			req.NeuronMulDense = mulDense
		}
	}

	if len(mulMoEPushes) > 0 {
		mulMoE, err := buildNeuronMulMoE(mulMoEPushes)
		if err != nil {
			return fmt.Errorf("neuron mul moe: %w", err)
		}
		if len(mulMoE) > 0 {
			req.NeuronMulMoE = mulMoE
		}
	}

	req.NeuronSteerHash = api.NeuronSteerHash(req.Options.ResolvedNeurons)
	return nil
}

// buildNeuronMulDense builds per-layer F32[n_ff] pre-down scale vectors (ones
// everywhere except pushed channels; multiple pushes on one channel multiply).
func buildNeuronMulDense(modelPath string, pushes []api.NeuronPush) (map[int][]float32, error) {
	out := make(map[int][]float32)
	for _, p := range pushes {
		if p.Layer < 0 {
			return nil, fmt.Errorf("layer %d must be non-negative", p.Layer)
		}
		if p.N < 0 {
			return nil, fmt.Errorf("layer %d: channel %d must be non-negative", p.Layer, p.N)
		}
		vec, ok := out[p.Layer]
		if !ok {
			nFF, err := denseFFNWidth(modelPath, p.Layer)
			if err != nil {
				return nil, err
			}
			vec = make([]float32, nFF)
			for i := range vec {
				vec[i] = 1
			}
			out[p.Layer] = vec
		}
		if p.N >= len(vec) {
			return nil, fmt.Errorf("layer %d: channel %d out of range [0,%d)", p.Layer, p.N, len(vec))
		}
		vec[p.N] *= p.Raw
	}
	return out, nil
}

// buildNeuronMulMoE builds per-layer routed-expert pre-down mul slots (merging
// duplicate (expert, channel) pairs by multiplying their factors).
func buildNeuronMulMoE(pushes []api.NeuronPush) (map[int][]NeuronMulMoESlot, error) {
	out := make(map[int][]NeuronMulMoESlot)
	for _, p := range pushes {
		if p.Layer < 0 {
			return nil, fmt.Errorf("layer %d must be non-negative", p.Layer)
		}
		if p.N < 0 {
			return nil, fmt.Errorf("layer %d: channel %d must be non-negative", p.Layer, p.N)
		}
		if p.Expert == nil {
			continue
		}
		expert := *p.Expert
		if expert < 0 {
			return nil, fmt.Errorf("layer %d: shared expert (%d) mul is not supported on llama-server", p.Layer, expert)
		}
		slots := out[p.Layer]
		merged := false
		for i := range slots {
			if slots[i].Expert == expert && slots[i].Channel == p.N {
				slots[i].Factor *= p.Raw
				merged = true
				break
			}
		}
		if !merged {
			if len(slots) >= maxNeuronMulMoESlots {
				return nil, fmt.Errorf("layer %d: exceeds max %d MoE mul slots", p.Layer, maxNeuronMulMoESlots)
			}
			slots = append(slots, NeuronMulMoESlot{
				Expert:  expert,
				Channel: p.N,
				Factor:  p.Raw,
			})
		}
		out[p.Layer] = slots
	}
	return out, nil
}

// denseFFNWidth returns the pre-down feed-forward width (n_ff) for a dense layer
// from cached GGUF headers (zero weight reads).
func denseFFNWidth(modelPath string, layer int) (int, error) {
	if layer < 0 {
		return 0, fmt.Errorf("layer %d must be non-negative", layer)
	}
	if modelPath == "" {
		return 0, fmt.Errorf("model path is empty")
	}
	g, err := LoadModelMetadata(modelPath)
	if err != nil {
		return 0, err
	}
	arch := g.KV().Architecture()
	var name string
	switch arch {
	case "t5":
		name = fmt.Sprintf("dec.blk.%d.ffn_down.weight", layer)
	case "t5encoder":
		name = fmt.Sprintf("enc.blk.%d.ffn_down.weight", layer)
	default:
		name = fmt.Sprintf("blk.%d.ffn_down.weight", layer)
	}
	for _, t := range g.Tensors().Items(name) {
		if t.Name == name && len(t.Shape) >= 2 && t.Shape[0] > 0 {
			return int(t.Shape[0]), nil
		}
	}
	if ffns := g.KV().FFNLength(); layer < len(ffns) && ffns[layer] > 0 {
		return int(ffns[layer]), nil
	}
	if nff := g.KV().Uint("feed_forward_length"); nff > 0 {
		return int(nff), nil
	}
	return 0, fmt.Errorf("layer %d: unable to determine feed_forward_length from %s", layer, modelPath)
}

func attachNeuronResidualsToMap(dst map[string]any, req CompletionRequest) {
	if len(req.NeuronResiduals) > 0 {
		dst["neuron_residuals"] = req.NeuronResiduals
	}
	if len(req.NeuronExpertResiduals) > 0 {
		dst["neuron_expert_residuals"] = req.NeuronExpertResiduals
	}
	if len(req.NeuronMulDense) > 0 {
		dst["neuron_mul_dense"] = req.NeuronMulDense
	}
	if len(req.NeuronMulMoE) > 0 {
		dst["neuron_mul_moe"] = req.NeuronMulMoE
	}
	if req.NeuronSteerHash != 0 {
		dst["neuron_steer_hash"] = req.NeuronSteerHash
	}
}
