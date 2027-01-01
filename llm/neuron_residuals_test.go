package llm

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"testing"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func writeTestNeuronGGUF(t *testing.T, kv ggml.KV, tensors []*ggml.Tensor) string {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "neuron-*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := ggml.WriteGGUF(f, kv, tensors); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return f.Name()
}

func testF32Tensor(name string, shape []uint64, vals []float32) *ggml.Tensor {
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return &ggml.Tensor{
		Name:     name,
		Kind:     uint32(ggml.TensorTypeF32),
		Shape:    shape,
		WriterTo: bytes.NewReader(raw),
	}
}

// writeDenseNeuronFixture creates a minimal 1-layer dense GGUF with
// blk.0.ffn_down.weight of shape {n_ff=4, n_embd=3}:
//
//	col 0 = [1, 5, 9]
//	col 1 = [2, 6, 10]
//	col 2 = [3, 7, 11]
//	col 3 = [4, 8, 12]
func writeDenseNeuronFixture(t *testing.T) string {
	t.Helper()
	vals := []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
	}
	return writeTestNeuronGGUF(t, ggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(3),
		"qwen3.feed_forward_length": uint32(4),
	}, []*ggml.Tensor{
		testF32Tensor("blk.0.ffn_down.weight", []uint64{4, 3}, vals),
	})
}

// writeMoENeuronFixture creates a minimal 1-layer MoE GGUF with
// blk.0.ffn_down_exps.weight of shape {n_ff=3, n_embd=2, n_expert=2} and
// blk.0.ffn_down_shexp.weight of shape {n_ff=3, n_embd=2}.
func writeMoENeuronFixture(t *testing.T) string {
	t.Helper()
	exps := []float32{
		// expert 0: row 0 = [1,2,3], row 1 = [4,5,6] -> col 0 = [1,4]
		1, 2, 3,
		4, 5, 6,
		// expert 1: row 0 = [10,20,30], row 1 = [40,50,60] -> col 1 = [20,50]
		10, 20, 30,
		40, 50, 60,
	}
	shexp := []float32{
		// shared: col 2 = [9, 12]
		7, 8, 9,
		10, 11, 12,
	}
	return writeTestNeuronGGUF(t, ggml.KV{
		"general.architecture":         "qwen3moe",
		"general.alignment":            uint32(32),
		"qwen3moe.block_count":         uint32(1),
		"qwen3moe.embedding_length":    uint32(2),
		"qwen3moe.feed_forward_length": uint32(3),
		"qwen3moe.expert_count":        uint32(2),
	}, []*ggml.Tensor{
		testF32Tensor("blk.0.ffn_down_exps.weight", []uint64{3, 2, 2}, exps),
		testF32Tensor("blk.0.ffn_down_shexp.weight", []uint64{3, 2}, shexp),
	})
}

func TestAttachNeuronResidualsEmpty(t *testing.T) {
	t.Parallel()

	// Nil options and empty ResolvedNeurons must succeed with zero overhead (no GGUF open).
	if err := attachNeuronResiduals(nil, ""); err != nil {
		t.Fatalf("nil req: %v", err)
	}
	req := CompletionRequest{}
	if err := attachNeuronResiduals(&req, "/nonexistent/model.gguf"); err != nil {
		t.Fatalf("nil options: %v", err)
	}
	opts := api.DefaultOptions()
	req.Options = &opts
	if err := attachNeuronResiduals(&req, "/nonexistent/model.gguf"); err != nil {
		t.Fatalf("empty resolved neurons: %v", err)
	}
	if req.NeuronResiduals != nil || req.NeuronExpertResiduals != nil ||
		req.NeuronMulDense != nil || req.NeuronMulMoE != nil || req.NeuronSteerHash != 0 {
		t.Fatalf("expected all neuron fields empty, got %+v", req)
	}

	// No-op pushes (add Raw=0, mul Raw=1) must also leave all fields empty.
	opts.ResolvedNeurons = []api.NeuronPush{
		{Layer: 0, N: 0, Raw: 0, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 1, Raw: 1, Mode: api.NeuronModeMul},
	}
	if err := attachNeuronResiduals(&req, "/nonexistent/model.gguf"); err != nil {
		t.Fatalf("no-op pushes: %v", err)
	}
	if req.NeuronResiduals != nil || req.NeuronMulDense != nil || req.NeuronSteerHash != 0 {
		t.Fatalf("expected all neuron fields empty for no-op pushes, got %+v", req)
	}
}

func TestAttachNeuronResidualsDenseAdd(t *testing.T) {
	t.Parallel()
	modelPath := writeDenseNeuronFixture(t)

	pushes := []api.NeuronPush{
		{Layer: 0, N: 0, Raw: 2, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 2, Raw: -1, Mode: api.NeuronModeAdd},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	req := CompletionRequest{Options: &opts}

	if err := attachNeuronResiduals(&req, modelPath); err != nil {
		t.Fatalf("attachNeuronResiduals: %v", err)
	}
	// 2 * [1, 5, 9] + (-1) * [3, 7, 11] = [-1, 3, 7]
	want := []float32{-1, 3, 7}
	got := req.NeuronResiduals[0]
	if len(got) != len(want) {
		t.Fatalf("NeuronResiduals[0] len=%d want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("NeuronResiduals[0] = %v, want %v", got, want)
		}
	}
	if req.NeuronMulDense != nil || req.NeuronMulMoE != nil || req.NeuronExpertResiduals != nil {
		t.Fatalf("unexpected non-dense-add fields populated: %+v", req)
	}
	wantHash := api.NeuronSteerHash(pushes)
	if req.NeuronSteerHash == 0 || req.NeuronSteerHash != wantHash {
		t.Fatalf("NeuronSteerHash = %d, want %d", req.NeuronSteerHash, wantHash)
	}
}

func TestAttachNeuronResidualsDenseMul(t *testing.T) {
	t.Parallel()
	modelPath := writeDenseNeuronFixture(t)

	// Two muls on channel 1 multiply (0.5 * 3.0 = 1.5); channel 3 silenced (0.0).
	pushes := []api.NeuronPush{
		{Layer: 0, N: 1, Raw: 0.5, Mode: api.NeuronModeMul},
		{Layer: 0, N: 1, Raw: 3.0, Mode: api.NeuronModeMul},
		{Layer: 0, N: 3, Raw: 0.0, Mode: api.NeuronModeMul},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	req := CompletionRequest{Options: &opts}

	if err := attachNeuronResiduals(&req, modelPath); err != nil {
		t.Fatalf("attachNeuronResiduals mul: %v", err)
	}
	want := []float32{1, 1.5, 1, 0}
	got := req.NeuronMulDense[0]
	if len(got) != len(want) {
		t.Fatalf("NeuronMulDense[0] len=%d want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("NeuronMulDense[0] = %v, want %v", got, want)
		}
	}
	if req.NeuronResiduals != nil || req.NeuronExpertResiduals != nil || req.NeuronMulMoE != nil {
		t.Fatalf("unexpected non-mul-dense fields populated: %+v", req)
	}
	wantHash := api.NeuronSteerHash(pushes)
	if req.NeuronSteerHash == 0 || req.NeuronSteerHash != wantHash {
		t.Fatalf("NeuronSteerHash = %d, want %d", req.NeuronSteerHash, wantHash)
	}
}

func TestAttachNeuronResidualsCombinedAddAndMul(t *testing.T) {
	t.Parallel()
	modelPath := writeDenseNeuronFixture(t)

	pushes := []api.NeuronPush{
		{Layer: 0, N: 0, Raw: 3, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 2, Raw: 0.25, Mode: api.NeuronModeMul},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	req := CompletionRequest{Options: &opts}

	if err := attachNeuronResiduals(&req, modelPath); err != nil {
		t.Fatalf("attachNeuronResiduals combined: %v", err)
	}
	wantAdd := []float32{3, 15, 27}
	wantMul := []float32{1, 1, 0.25, 1}
	if got := req.NeuronResiduals[0]; len(got) != len(wantAdd) {
		t.Fatalf("NeuronResiduals[0] = %v, want %v", got, wantAdd)
	} else {
		for i := range wantAdd {
			if math.Abs(float64(got[i]-wantAdd[i])) > 1e-5 {
				t.Fatalf("NeuronResiduals[0] = %v, want %v", got, wantAdd)
			}
		}
	}
	if got := req.NeuronMulDense[0]; len(got) != len(wantMul) {
		t.Fatalf("NeuronMulDense[0] = %v, want %v", got, wantMul)
	} else {
		for i := range wantMul {
			if math.Abs(float64(got[i]-wantMul[i])) > 1e-5 {
				t.Fatalf("NeuronMulDense[0] = %v, want %v", got, wantMul)
			}
		}
	}
	if req.NeuronSteerHash != api.NeuronSteerHash(pushes) || req.NeuronSteerHash == 0 {
		t.Fatalf("NeuronSteerHash = %d, want %d", req.NeuronSteerHash, api.NeuronSteerHash(pushes))
	}
}

func TestAttachNeuronResidualsMoEAddAndMul(t *testing.T) {
	t.Parallel()
	modelPath := writeMoENeuronFixture(t)

	exp1 := 1
	shared := api.ExpertShared
	pushes := []api.NeuronPush{
		{Layer: 0, Expert: &exp1, N: 1, Raw: 2, Mode: api.NeuronModeAdd},
		{Layer: 0, Expert: &shared, N: 2, Raw: 1, Mode: api.NeuronModeAdd},
		{Layer: 0, Expert: &exp1, N: 0, Raw: 0.5, Mode: api.NeuronModeMul},
		{Layer: 0, Expert: &exp1, N: 0, Raw: 4.0, Mode: api.NeuronModeMul},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	req := CompletionRequest{Options: &opts}

	if err := attachNeuronResiduals(&req, modelPath); err != nil {
		t.Fatalf("attachNeuronResiduals MoE: %v", err)
	}
	// expert 1 col 1 = [20, 50] * 2 = [40, 100]
	if got := req.NeuronExpertResiduals[0][1]; len(got) != 2 || got[0] != 40 || got[1] != 100 {
		t.Fatalf("NeuronExpertResiduals[0][1] = %v, want [40 100]", got)
	}
	// shared col 2 = [9, 12] * 1 = [9, 12]
	if got := req.NeuronExpertResiduals[0][api.ExpertShared]; len(got) != 2 || got[0] != 9 || got[1] != 12 {
		t.Fatalf("NeuronExpertResiduals[0][-1] = %v, want [9 12]", got)
	}
	// mul moe merged: (expert=1, channel=0, factor=0.5*4.0=2.0)
	slots := req.NeuronMulMoE[0]
	if len(slots) != 1 || slots[0].Expert != 1 || slots[0].Channel != 0 || slots[0].Factor != 2.0 {
		t.Fatalf("NeuronMulMoE[0] = %+v, want [{Expert:1 Channel:0 Factor:2}]", slots)
	}
	if req.NeuronSteerHash != api.NeuronSteerHash(pushes) || req.NeuronSteerHash == 0 {
		t.Fatalf("NeuronSteerHash = %d, want %d", req.NeuronSteerHash, api.NeuronSteerHash(pushes))
	}

	// Shared expert mul is rejected explicitly.
	badOpts := api.DefaultOptions()
	badOpts.ResolvedNeurons = []api.NeuronPush{
		{Layer: 0, Expert: &shared, N: 0, Raw: 0.5, Mode: api.NeuronModeMul},
	}
	if err := attachNeuronResiduals(&CompletionRequest{Options: &badOpts}, modelPath); err == nil {
		t.Fatal("expected error for shared expert mul on llama-server")
	}
}

func TestLlamaServerHTTPCompletionForwardsNeuronSteering(t *testing.T) {
	t.Parallel()
	modelPath := writeDenseNeuronFixture(t)

	var capturedRaw []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			var buf bytes.Buffer
			_, _ = buf.ReadFrom(r.Body)
			capturedRaw = buf.Bytes()
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"stop_type":"eos","timings":{"prompt_n":2,"predicted_n":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	runner := &llamaServerRunner{
		port:      portInt,
		cmd:       fakeRunningCmd(),
		sem:       semaphore.NewWeighted(1),
		modelPath: modelPath,
		options:   api.Options{Runner: api.Runner{NumCtx: 2048}},
	}

	// 1. Combined add + mul pushes are serialized in exact server-schema.cpp wire format.
	pushes := []api.NeuronPush{
		{Layer: 0, N: 1, Raw: 2, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 2, Raw: 0.5, Mode: api.NeuronModeMul},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	if err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "hello",
		Options: &opts,
	}, func(CompletionResponse) {}); err != nil {
		t.Fatalf("steered Completion error: %v", err)
	}

	dec := json.NewDecoder(bytes.NewReader(capturedRaw))
	dec.UseNumber()
	var body map[string]any
	if err := dec.Decode(&body); err != nil {
		t.Fatalf("decode captured body: %v (raw=%s)", err, string(capturedRaw))
	}

	// neuron_residuals: {"0": [4, 12, 20]} (2 * col 1 = 2 * [2, 6, 10])
	resMap, ok := body["neuron_residuals"].(map[string]any)
	if !ok {
		t.Fatalf("neuron_residuals missing or wrong type: %#v", body["neuron_residuals"])
	}
	res0, ok := resMap["0"].([]any)
	if !ok || len(res0) != 3 {
		t.Fatalf("neuron_residuals[\"0\"] = %#v, want 3-element array", resMap["0"])
	}
	wantRes := []float64{4, 12, 20}
	for i, want := range wantRes {
		got, err := res0[i].(json.Number).Float64()
		if err != nil || math.Abs(got-want) > 1e-5 {
			t.Fatalf("neuron_residuals[\"0\"][%d] = %v, want %v", i, res0[i], want)
		}
	}

	// neuron_mul_dense: {"0": [1, 1, 0.5, 1]}
	mulMap, ok := body["neuron_mul_dense"].(map[string]any)
	if !ok {
		t.Fatalf("neuron_mul_dense missing or wrong type: %#v", body["neuron_mul_dense"])
	}
	mul0, ok := mulMap["0"].([]any)
	if !ok || len(mul0) != 4 {
		t.Fatalf("neuron_mul_dense[\"0\"] = %#v, want 4-element array", mulMap["0"])
	}
	wantMul := []float64{1, 1, 0.5, 1}
	for i, want := range wantMul {
		got, err := mul0[i].(json.Number).Float64()
		if err != nil || math.Abs(got-want) > 1e-5 {
			t.Fatalf("neuron_mul_dense[\"0\"][%d] = %v, want %v", i, mul0[i], want)
		}
	}

	// neuron_steer_hash: uint64 JSON number (matches server-schema.cpp .is_number() / .get<uint64_t>()).
	hashNum, ok := body["neuron_steer_hash"].(json.Number)
	if !ok {
		t.Fatalf("neuron_steer_hash missing or not a JSON number: %#v (%T)", body["neuron_steer_hash"], body["neuron_steer_hash"])
	}
	gotHash, err := strconv.ParseUint(hashNum.String(), 10, 64)
	if err != nil {
		t.Fatalf("parse neuron_steer_hash %q as uint64: %v", hashNum.String(), err)
	}
	wantHash := api.NeuronSteerHash(pushes)
	if gotHash != wantHash || gotHash == 0 {
		t.Fatalf("neuron_steer_hash = %d, want %d", gotHash, wantHash)
	}

	// Unused MoE fields must be omitted.
	if _, exists := body["neuron_expert_residuals"]; exists {
		t.Fatalf("neuron_expert_residuals should be omitted for dense steer, got %#v", body["neuron_expert_residuals"])
	}
	if _, exists := body["neuron_mul_moe"]; exists {
		t.Fatalf("neuron_mul_moe should be omitted for dense steer, got %#v", body["neuron_mul_moe"])
	}

	// 2. Empty ResolvedNeurons must omit ALL neuron steering keys.
	capturedRaw = nil
	emptyOpts := api.DefaultOptions()
	if err := runner.Completion(t.Context(), CompletionRequest{
		Prompt:  "hello unsteered",
		Options: &emptyOpts,
	}, func(CompletionResponse) {}); err != nil {
		t.Fatalf("unsteered Completion error: %v", err)
	}

	var unsteeredBody map[string]any
	if err := json.Unmarshal(capturedRaw, &unsteeredBody); err != nil {
		t.Fatalf("decode unsteered body: %v", err)
	}
	for _, key := range []string{
		"neuron_residuals",
		"neuron_expert_residuals",
		"neuron_mul_dense",
		"neuron_mul_moe",
		"neuron_steer_hash",
	} {
		if _, exists := unsteeredBody[key]; exists {
			t.Errorf("unsteered /completion body unexpectedly contains %q: %#v", key, unsteeredBody[key])
		}
	}
}

func TestLlamaServerLegacyCompletionAttachesNeuronResiduals(t *testing.T) {
	t.Parallel()
	modelPath := writeDenseNeuronFixture(t)

	var captured CompletionRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			fmt.Fprintf(w, `{"status":%d}`, ServerStatusReady)
		case "/completion":
			if err := json.NewDecoder(r.Body).Decode(&captured); err != nil {
				t.Errorf("decode legacy /completion body: %v", err)
				return
			}
			fmt.Fprintln(w, `{"content":"ok","done":true}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	defer srv.Close()

	parts := strings.Split(srv.URL, ":")
	var portInt int
	fmt.Sscanf(parts[len(parts)-1], "%d", &portInt)

	s := &llamaServer{
		llmServer: llmServer{
			port:      portInt,
			cmd:       fakeRunningCmd(),
			sem:       semaphore.NewWeighted(1),
			modelPath: modelPath,
			options:   api.Options{Runner: api.Runner{NumCtx: 2048}},
		},
	}

	pushes := []api.NeuronPush{
		{Layer: 0, N: 0, Raw: 1, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 3, Raw: 0, Mode: api.NeuronModeMul},
	}
	opts := api.DefaultOptions()
	opts.ResolvedNeurons = pushes
	if err := s.Completion(t.Context(), CompletionRequest{
		Prompt:  "legacy steer",
		Options: &opts,
	}, func(CompletionResponse) {}); err != nil {
		t.Fatalf("llamaServer.Completion error: %v", err)
	}

	if got := captured.NeuronResiduals[0]; len(got) != 3 || got[0] != 1 || got[1] != 5 || got[2] != 9 {
		t.Fatalf("legacy NeuronResiduals[0] = %v, want [1 5 9]", got)
	}
	if got := captured.NeuronMulDense[0]; len(got) != 4 || got[0] != 1 || got[1] != 1 || got[2] != 1 || got[3] != 0 {
		t.Fatalf("legacy NeuronMulDense[0] = %v, want [1 1 1 0]", got)
	}
	if captured.NeuronSteerHash != api.NeuronSteerHash(pushes) {
		t.Fatalf("legacy NeuronSteerHash = %d, want %d", captured.NeuronSteerHash, api.NeuronSteerHash(pushes))
	}
}
