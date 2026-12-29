// llama_server.go wraps the llama-server binary as a subprocess
//
// Ollama uses two chat paths with llama-server. Models with explicit Ollama
// renderers/parsers, Harmony handling, MLX, or an enabled Go TEMPLATE layer
// still render prompts in Go and call /completion. Other GGUF chat models use
// llama-server's chat_template handling through /v1/chat/completions.
//
// For structured output, a JSON schema is passed to llama-server via its
// json_schema field and the "json" format as a builtin grammar via the grammar
// field. A format that applies after a response's thinking is sent as a
// grammar built around the GBNF llama-server itself derives from the schema.
// M15f also accepts {"type":"gbnf","grammar":"..."}.
//
// llama-server auto-detects GPU layers (-ngl), thread count (-t), and flash
// attention (--flash-attn).
package llm

import (
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/ml"
)

// DefaultEmbeddingNumBatch is the default NumBatch used for embedding models
// when neither the model nor the request specifies num_batch.
const (
	DefaultEmbeddingNumBatch             = 2048
	openEndedGenerationContextMultiplier = 10
)

const (
	llamaArgFitTargetEnv = "LLAMA_ARG_FIT_TARGET"
	bytesPerMiB          = 1 << 20

	// mmprojOffloadHeadroom leaves 1 GiB for backend buffers beyond projector weights.
	mmprojOffloadHeadroom = 1 << 30
)

// DefaultEmbeddingNumBatchForContext caps the embedding batch default to the
// active context length before it is passed to llama-server.
func DefaultEmbeddingNumBatchForContext(numCtx int) int {
	if numCtx > 0 {
		return min(DefaultEmbeddingNumBatch, numCtx)
	}
	return DefaultEmbeddingNumBatch
}

// WithDefaultEmbeddingNumBatch applies the llama-server embedding batch
// default to a copy of opts.
func WithDefaultEmbeddingNumBatch(opts api.Options) api.Options {
	opts.NumBatch = DefaultEmbeddingNumBatchForContext(opts.NumCtx)
	return opts
}

func boundedNumPredict(numPredict, numCtx int) int {
	if numCtx <= 0 {
		return numPredict
	}
	// Ollama's default num_predict=-1 means "generate until a stop condition".
	// llama-server still needs a finite request budget, so keep open-ended
	// generations bounded while allowing several full context windows.
	limit := openEndedGenerationContextMultiplier * numCtx
	if numPredict < 0 || numPredict > limit {
		return limit
	}
	return numPredict
}

// llamaServerRunner wraps an upstream llama-server process and implements the LlamaServer interface.
// It communicates with llama-server over HTTP.
type llamaServerRunner struct {
	port               int
	cmd                *exec.Cmd
	done               chan struct{}
	doneErr            error
	client             *http.Client
	memoryMu           sync.RWMutex
	memTotal           uint64 // actual total buffer size parsed from llama-server logs (bytes)
	memGPU             uint64 // actual GPU buffer size parsed from llama-server logs (bytes)
	memModelFileBacked uint64 // model weight bytes mirroring on-disk file (mmap + device copies)
	memCPUMappedModel  uint64 // mmap-backed CPU model buffers (e.g. CPU_Mapped)
	gpuLayers          uint64 // model layers loaded on GPU, parsed from llama-server logs
	gpuLayerOverflow   int    // number of GPU-selected layers partially overflowed to CPU
	status             *StatusWriter
	options            api.Options
	modelPath          string
	// mediaMarker must match the LLAMA_MEDIA_MARKER value passed to llama-server.
	// llama.cpp randomizes this by default; Ollama renders stable [img-N] markers
	// and rewrites them before forwarding the request.
	mediaMarker string

	// Per-device VRAM tracking, populated from llama-server log parsing.
	// Keys are device names from llama-server output (e.g., "CUDA0", "ROCm0", "MTL0").
	vramByDevice map[string]uint64

	// System-reported free VRAM per device at model load time, parsed from
	// "using device CUDA0 ... - 15221 MiB free" log lines. This reflects
	// real system state including external VRAM consumers (on platforms where
	// the GPU driver reports accurately). Keys match vramByDevice (e.g., "CUDA0").
	systemFreeAtLoad map[string]uint64

	// gpus is the list of GPU devices assigned to this runner at creation time,
	// used to map DeviceIDs to device names for VRAMByGPU lookups.
	gpus []ml.DeviceInfo

	ggml          *ggml.GGML
	totalLayers   uint64 // maximum offloadable model layers
	loadStart     time.Time
	loadActivity  atomic.Int64
	loadTracking  atomic.Bool
	rawEmbeddings bool
	layaTokCache  tokenizeCache // Laya pack /tokenize memo (llama_server_decisions.go)
	// scoreLiteralTokCache memoises System One candidate-only tokenization
	// (parse_special=false), which depends on the label text alone.
	scoreLiteralTokCache tokenizeCache

	sem *semaphore.Weighted

	launch                  llamaServerLaunchConfig
	output                  *memoryParsingWriter
	mmprojOffloadOOMRetried bool

	// Recorded at spawn time so a later rebuild of llama-server (same path,
	// newer mtime) can be detected without restarting zerollama serve itself.
	serverBinPath    string
	serverBinModTime time.Time
}

type llamaServerLaunchConfig struct {
	modelPath            string
	modelArch            string
	projectors           []string
	mmprojMemory         uint64
	modelLayers          uint64
	adapters             []string
	opts                 api.Options
	numParallel          int
	kvCacheType          string
	ubatchSize           int     // 0 → same as opts.NumBatch (L1 may set ub≠b)
	forceFlashAttn       bool    // L1 profile flash_attn when OLLAMA_FLASH_ATTENTION unset
	draftPMin            float64 // L1 draft_p_min → --spec-draft-p-min when speculative on
	gpuProfileID         string
	embedding            bool
	config               LlamaServerConfig
	gpus                 []ml.DeviceInfo
	gpuLibs              []string
	extraEnvs            map[string]string
	forceNoMMProjOffload bool
	ggufKV               ggml.KV // raw GGUF KV for feature detection
}

func newLlamaServerHTTPClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DisableKeepAlives: true,
			Proxy:             nil,
		},
	}
}

var defaultLlamaServerHTTPClient = newLlamaServerHTTPClient()

func (s *llamaServerRunner) httpClient() *http.Client {
	if s.client != nil {
		return s.client
	}
	return defaultLlamaServerHTTPClient
}

func (s *llamaServerRunner) ModelPath() string {
	return s.modelPath
}

func (s *llamaServerRunner) Pid() int {
	if s.cmd != nil && s.cmd.Process != nil {
		return s.cmd.Process.Pid
	}
	return 0
}

func (s *llamaServerRunner) GetPort() int {
	return s.port
}

func (s *llamaServerRunner) HasExited() bool {
	return s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0
}

// BinaryStale reports whether the llama-server binary this runner was spawned
// from has since been rebuilt in place (same resolved path, newer mtime) —
// e.g. via ./scripts/build/build_llama_server.sh or ./scripts/build/build_zerollama_mac.sh
// while this runner was still alive. The scheduler uses this to force a
// reload instead of silently keeping a stale subprocess running forever.
func (s *llamaServerRunner) BinaryStale() bool {
	if s.serverBinPath == "" || s.serverBinModTime.IsZero() {
		return false
	}
	exe, err := FindLlamaServer()
	if err != nil || exe != s.serverBinPath {
		// Path resolution changed (e.g. env override added/removed) — let the
		// normal reload paths handle that; don't force an unload here.
		return false
	}
	st, err := os.Stat(exe)
	if err != nil {
		return false
	}
	return st.ModTime().After(s.serverBinModTime)
}

// FindLlamaServer locates the llama-server binary in lib/ollama/.
// There is a single binary that dynamically loads GPU backends at runtime.
//
// Discovery order: LLAMA_SERVER_BIN → unified ../llama.cpp build → Flash-MoE → packaged layouts.
// WHY unified second: one elizaOS @ LLAMA_CPP_COMMIT tree; avoid stale eliza-llama.cpp siblings.
func FindLlamaServer() (string, error) {
	if override := strings.TrimSpace(os.Getenv("LLAMA_SERVER_BIN")); override != "" {
		if abs, err := filepath.Abs(override); err == nil {
			override = abs
		}
		if isUsableLlamaServerBin(override) {
			return override, nil
		}
		return "", fmt.Errorf("llama-server binary not found at LLAMA_SERVER_BIN=%s", override)
	}
	if path, ok := unifiedLlamaServerBinExists(); ok {
		return path, nil
	}
	if preferFlashMoELlamaServer() {
		if bin, err := FindFlashMoELlamaServer(); err == nil {
			return bin, nil
		}
	}
	path, candidates, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch())
	if err != nil {
		return "", fmt.Errorf("llama-server binary not found (checked: %s). Run 'cmake -S llama/server --preset cpu && cmake --build --preset cpu' first", strings.Join(candidates, ", "))
	}
	return path, nil
}

// startLlamaServer spawns the upstream llama-server process with appropriate CLI flags.
func startLlamaServer(launch llamaServerLaunchConfig, out io.Writer) (cmd *exec.Cmd, port int, err error) {
	exe, err := FindLlamaServer()
	if err != nil {
		return nil, 0, err
	}

	// Allocate a port
	port = 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		var l *net.TCPListener
		if l, err = net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		slog.Debug("ResolveTCPAddr failed, using random port")
		port = rand.Intn(65535-49152) + 49152
	}

	// Build CLI flags — minimal set, let llama-server auto-detect the rest
	params := []string{
		"--model", launch.modelPath,
		"--port", strconv.Itoa(port),
		"--host", "127.0.0.1",
		"--no-webui",
		"--offline",
		"-c", strconv.Itoa(launch.opts.NumCtx * launch.numParallel),
		"-np", strconv.Itoa(launch.numParallel),
	}
	params = appendLlamaServerLogArgs(params)
	params = appendJinjaArgs(params, launch.config)

	params = appendMMProjArgs(params, launch)
	params = appendSpeculativeArgs(params, exe, launch.config, launch.opts)
	if launch.draftPMin > 0 {
		// Only emit when speculative decode is active (profile draft_p_min).
		for i := 0; i+1 < len(params); i++ {
			if params[i] == "--spec-type" && params[i+1] != "" && params[i+1] != "none" {
				params = append(params, "--spec-draft-p-min", strconv.FormatFloat(launch.draftPMin, 'f', -1, 64))
				break
			}
		}
	}

	vlArch := launch.modelArch
	if launch.config.QwenVL {
		vlArch = "qwen3vl"
	}
	params = append(params, qwenVLServerArgs(vlArch)...)

	// LoRA adapters
	for _, adapter := range launch.adapters {
		params = append(params, "--lora", adapter)
	}

	// UseMmap
	if launch.opts.UseMMap != nil && !*launch.opts.UseMMap {
		params = append(params, "--no-mmap")
	}

	// KV cache type
	if launch.kvCacheType != "" {
		params = append(params, "--cache-type-k", launch.kvCacheType, "--cache-type-v", launch.kvCacheType)
	}

	params = appendFlashAttentionArgsForLaunch(params, launch)

	params = appendBatchArgsWithUBatch(params, launch.opts, launch.embedding, launch.numParallel, launch.ubatchSize)
	if launch.embedding && ggufIsRerank(launch.ggufKV) {
		params = append(params, "--reranking")
	}
	if launch.embedding && ggufNeedsDecisionPoolingNone(launch.ggufKV) {
		// Per-token states for clef_head (LAST pooling collapses score_fields).
		params = append(params, "--pooling", "none")
	}
	if ggufIsLaya(launch.ggufKV) {
		params = append(params, "--decisions")
	}
	// MultiDecode forest endpoint (MD1) — only when binary advertises the flag.
	params = appendMultidecodeArg(params, exe, launch.embedding)

	// GPU layer offloading — only pass an exact count when the caller asked for
	// a real partial/full pin. Default (-1) and Modelfile/eliza sentinel 999
	// ("all layers") omit -ngl so llama-server --fit can reduce layers to free
	// VRAM. Passing -ngl 999 pins full offload and aborts fit
	// ("n_gpu_layers already set by user"), which OOMs ~14 GiB IQ2 models on
	// 16 GiB cards (e.g. Nemotron-Super-49B virtuoso).
	if ngl, ok := llamaServerNGLArg(launch.opts.NumGPU); ok {
		params = append(params, "-ngl", ngl)
	}

	// Thread count — only pass if user explicitly set it.
	// Default behavior: let llama-server auto-detect.
	if launch.opts.NumThread > 0 {
		params = append(params, "-t", strconv.Itoa(launch.opts.NumThread))
	}

	params = appendGPUPlacementArgs(params, launch.opts, launch.config.SingleGPU, len(launch.gpus))
	if launch.config.ReasoningOff {
		// LFM3-Omni's chat template opens a think block. The checkpoint does not fill it.
		params = append(params, "--reasoning", "off")
	}

	params = appendContextShiftArgs(params, launch.opts, launch.config.ContextShift)

	params = appendFlashMoEArgs(params, launch.opts)

	// Set up library paths for GPU backend discovery
	cmd = exec.Command(exe, params...)

	if out != nil {
		// os/exec serializes Write calls when stdout and stderr share a writer.
		cmd.Stdout = out
		cmd.Stderr = out
	}
	cmd.SysProcAttr = LlamaServerSysProcAttr
	ApplyParentDeath(cmd)
	SetupLlamaServerCommandEnv(cmd, exe, launch.gpuLibs, launch.extraEnvsForStart())

	slog.Info("starting llama-server", "cmd", cmd)
	slog.Debug("subprocess", "", filteredEnv(cmd.Env))

	if err = cmd.Start(); err != nil {
		return nil, 0, err
	}
	return cmd, port, nil
}

// SetupLlamaServerCommandEnv configures the environment for a llama-server
// subprocess so discovery and real model runners use the same library search
// paths and GPU backend selection.
func SetupLlamaServerCommandEnv(cmd *exec.Cmd, exe string, gpuLibs []string, extraEnvs map[string]string) {
	cmd.Env = os.Environ()

	envUpdates := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		envUpdates[k] = v
	}

	libraryPaths := llamaServerLibraryPaths(exe, gpuLibs, envUpdates)
	pathEnv := llamaServerLibraryPathEnv()
	envUpdates[pathEnv] = strings.Join(libraryPaths, string(filepath.ListSeparator))

	applied := make(map[string]bool, len(envUpdates))
	for i := range cmd.Env {
		key, _, ok := strings.Cut(cmd.Env[i], "=")
		if !ok {
			continue
		}
		for updateKey, updateVal := range envUpdates {
			if strings.EqualFold(key, updateKey) {
				cmd.Env[i] = updateKey + "=" + updateVal
				applied[updateKey] = true
			}
		}
	}
	for key, val := range envUpdates {
		if !applied[key] {
			cmd.Env = append(cmd.Env, key+"="+val)
		}
	}
}

func llamaServerLibraryPathEnv() string {
	switch runtime.GOOS {
	case "windows":
		return "PATH"
	case "darwin":
		return "DYLD_LIBRARY_PATH"
	default:
		return "LD_LIBRARY_PATH"
	}
}

func llamaServerLibraryPaths(exe string, gpuLibs []string, envUpdates map[string]string) []string {
	llamaDir := filepath.Dir(exe)
	seen := map[string]bool{}
	var libraryPaths []string
	addPath := func(path string) {
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		libraryPaths = append(libraryPaths, path)
	}

	// Library path ordering:
	// 1. llama-server's own directory — ggml-base, ggml-cpu, libllama
	// 2. GPU variant directories — cublas, cudart, backend DLL/.so
	// 3. User/system library path
	addPath(llamaDir)
	for _, dir := range gpuLibs {
		if dir == ml.LibOllamaPath || dir == llamaDir {
			continue
		}
		if envUpdates["GGML_BACKEND_PATH"] == "" {
			if backend := findLlamaServerGPUBackend(dir); backend != "" {
				envUpdates["GGML_BACKEND_PATH"] = backend
			}
		}
		addPath(dir)
	}
	if libraryPath, ok := os.LookupEnv(llamaServerLibraryPathEnv()); ok {
		for _, dir := range filepath.SplitList(libraryPath) {
			addPath(dir)
		}
	}
	return adjustPlatformLibraryPaths(libraryPaths, gpuLibs)
}

func findLlamaServerGPUBackend(dir string) string {
	patterns := []string{
		"libggml-*.so*",
		"libggml-*.dylib",
		"libggml-*.dll",
		"ggml-*.dll",
	}
	var candidates []string
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(dir, pattern))
		candidates = append(candidates, matches...)
	}
	slices.Sort(candidates)

	for _, match := range candidates {
		if isLlamaServerGPUBackend(match) && exportsGgmlBackendInit(match) {
			return match
		}
	}
	return ""
}

// exportsGgmlBackendInit reports whether path is a ggml backend llama-server
// can dlopen. A real ELF shared object without ggml_backend_init is a stale
// runner plugin (the installed cuda_v12 libggml-cuda.so). Pointing
// GGML_BACKEND_PATH at it makes llama-server log "failed to find
// ggml_backend_init" and ignore that file. Files that are not ELF stay
// eligible so tests can use empty placeholders.
func exportsGgmlBackendInit(path string) bool {
	if runtime.GOOS != "linux" {
		return true
	}
	f, err := elf.Open(path)
	if err != nil {
		return true
	}
	defer f.Close()
	syms, err := f.DynamicSymbols()
	if err != nil {
		return true
	}
	for _, sym := range syms {
		if sym.Name == "ggml_backend_init" && sym.Section != elf.SHN_UNDEF {
			return true
		}
	}
	slog.Debug("skipping ggml backend that does not export ggml_backend_init", "path", path)
	return false
}

// StripModelDevicePins removes llama-server load pins from a discovery
// environment. The second discovery pass sets CUDA_VISIBLE_DEVICES to one
// ordinal, so the remaining GPU is renumbered CUDA0. A process-wide
// LLAMA_ARG_DEVICE=CUDA1 then makes --list-devices exit "invalid device"
// with an empty list, and that GPU is deleted. Both cards disappearing is
// how startup logs "no GPU found" while nvidia-smi still lists them.
// Model launches keep the pin; only enumeration calls this.
func StripModelDevicePins(env []string) []string {
	if len(env) == 0 {
		return env
	}
	out := make([]string, 0, len(env))
	for _, entry := range env {
		key, _, ok := strings.Cut(entry, "=")
		if ok && isModelDevicePin(key) {
			continue
		}
		out = append(out, entry)
	}
	return out
}

// rewriteSingleVisibleDevicePin maps a process-wide LLAMA_ARG_DEVICE onto
// the one GPU this launch can see. CUDA_VISIBLE_DEVICES renumbers that card
// to CUDA0, so an inherited CUDA1 pin exits "invalid device".
func rewriteSingleVisibleDevicePin(envs map[string]string, gpus []ml.DeviceInfo) {
	if len(gpus) != 1 || envs == nil {
		return
	}
	if _, ok := envs["CUDA_VISIBLE_DEVICES"]; !ok {
		return
	}
	envs["LLAMA_ARG_DEVICE"] = "CUDA0"
}

func isModelDevicePin(key string) bool {
	switch strings.ToUpper(key) {
	case "LLAMA_ARG_DEVICE", "LLAMA_ARG_MAIN_GPU":
		return true
	default:
		return false
	}
}

func isLlamaServerGPUBackend(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	for _, prefix := range []string{
		"libggml-base",
		"ggml-base",
		"libggml-cpu",
		"ggml-cpu",
	} {
		if strings.HasPrefix(name, prefix) {
			return false
		}
	}
	return true
}

func embeddingBatchSize(opts api.Options, numParallel int) int {
	batchSize := opts.NumBatch
	if batchSize <= 0 {
		return 0
	}
	if opts.NumCtx <= 0 {
		return batchSize
	}
	// llama-server embeddings need n_ubatch >= the tokenized sequence.
	// Chat default NumBatch is 512; that 400s BERT/nomic/gemma past ~512
	// tokens even when -c is the GGUF window (2k–8k). Match ggml: raise
	// batch to the parallel context window, never above it.
	ctxWindow := opts.NumCtx * max(numParallel, 1)
	if batchSize < ctxWindow {
		batchSize = ctxWindow
	}
	return min(batchSize, ctxWindow)
}

func appendLlamaServerLogArgs(params []string) []string {
	// Keep startup memory/offload lines visible for scheduler accounting.
	return append(params,
		"--log-verbosity", "4",
		"--no-log-prefix",
		"--no-log-timestamps",
	)
}

func appendBatchArgs(params []string, opts api.Options, embedding bool, numParallel int) []string {
	return appendBatchArgsWithUBatch(params, opts, embedding, numParallel, 0)
}

// appendBatchArgsWithUBatch sets -b/-ub. ubatch>0 allows L1 ubatch≠batch (e.g. 1024/256).
func appendBatchArgsWithUBatch(params []string, opts api.Options, embedding bool, numParallel, ubatch int) []string {
	if embedding {
		params = append(params, "--embedding")
		if batchSize := embeddingBatchSize(opts, numParallel); batchSize > 0 {
			params = append(params, "-b", strconv.Itoa(batchSize), "-ub", strconv.Itoa(batchSize))
		}
		return params
	}

	if opts.NumBatch > 0 {
		ub := opts.NumBatch
		if ubatch > 0 {
			ub = ubatch
		}
		params = append(params, "-b", strconv.Itoa(opts.NumBatch), "-ub", strconv.Itoa(ub))
	}
	return params
}

// LlamaServerFlashAttention resolves the flash-attention mode passed to llama-server.
func LlamaServerFlashAttention(gpus []ml.DeviceInfo) ml.FlashAttentionType {
	enabled := envconfig.FlashAttention(false)
	userSet := enabled == envconfig.FlashAttention(true)
	if userSet {
		if enabled {
			return ml.FlashAttentionEnabled
		}
		return ml.FlashAttentionDisabled
	}

	if !ml.FlashAttentionSupported(gpus) {
		return ml.FlashAttentionDisabled
	}
	return ml.FlashAttentionAuto
}

func appendFlashAttentionArgs(params []string, gpus []ml.DeviceInfo) []string {
	switch LlamaServerFlashAttention(gpus) {
	case ml.FlashAttentionEnabled:
		return append(params, "--flash-attn", "on")
	case ml.FlashAttentionDisabled:
		return append(params, "--flash-attn", "off")
	default:
		return append(params, "--flash-attn", "auto")
	}
}

func appendMainGPUArgs(params []string, opts api.Options) []string {
	if opts.MainGPU <= 0 {
		return params
	}

	return append(params, "--split-mode", "none", "--main-gpu", strconv.Itoa(opts.MainGPU))
}

// appendGPUPlacementArgs places a llama-server model across the visible GPUs.
// main_gpu of 1 or higher pins any model to that device. SingleGPU pins a
// realtime encoder to device 0 so it does not consume a dual-4090 pair.
// Two or more GPUs with neither of those set pass --split-mode layer, which
// is how a weight set past 24 GiB (Voxtral Small Q8, Qwen3-Omni Q8, Ultravox
// 70B Q4) uses both cards.
func appendGPUPlacementArgs(params []string, opts api.Options, singleGPU bool, gpuCount int) []string {
	if singleGPU && opts.MainGPU <= 0 {
		return append(params, "--split-mode", "none", "--main-gpu", "0")
	}
	if opts.MainGPU > 0 {
		return appendMainGPUArgs(params, opts)
	}
	if gpuCount > 1 {
		return append(params, "--split-mode", "layer")
	}
	return params
}

// llamaServerReportedDevices is the set the scheduler should charge for this
// load. A layer split occupies every visible GPU. A pin occupies one.
func llamaServerReportedDevices(gpus []ml.DeviceInfo, mainGPU int, singleGPU bool) []ml.DeviceID {
	if len(gpus) == 0 {
		return nil
	}
	pinned := singleGPU || (mainGPU > 0 && mainGPU < len(gpus))
	if !pinned {
		ids := make([]ml.DeviceID, len(gpus))
		for i := range gpus {
			ids[i] = gpus[i].DeviceID
		}
		return ids
	}
	idx := mainGPU
	if idx < 0 || idx >= len(gpus) {
		idx = 0
	}
	return []ml.DeviceID{gpus[idx].DeviceID}
}

// llamaServerNGLArg maps Ollama NumGPU to a llama-server -ngl value.
// ok=false means omit -ngl (auto / --fit). Matches runtime gpu_profiles:
// n_gpu_layers >= 999 → -1 (all / auto).
func llamaServerNGLArg(numGPU int) (ngl string, ok bool) {
	switch {
	case numGPU == 0:
		return "0", true
	case numGPU > 0 && numGPU < 999:
		return strconv.Itoa(numGPU), true
	default:
		// -1 default, or >=999 "all layers" Modelfile sentinel
		return "", false
	}
}

func appendMMProjArgs(params []string, launch llamaServerLaunchConfig) []string {
	if len(launch.projectors) == 0 {
		return params
	}

	// Upstream llama.cpp does not support --mmproj together with --spec-type draft-mtp
	// (CLIP load fails / generation corrupts). Prefer MTP text speed over vision for
	// these loads; vision requests should use a non-MTP tag.
	if llamaServerMTPActive(launch.config, launch.opts) {
		slog.Info("skipping mmproj with draft-mtp (unsupported together)",
			"model", launch.modelPath,
			"projector", launch.projectors[0],
			"spec_type", launch.config.SpecType,
		)
		return params
	}

	params = append(params, "--mmproj", launch.projectors[0])
	if disable, reason := launch.mmprojOffloadDisabled(); disable {
		slog.Info("disabling multimodal projector offload", "reason", reason, "model", launch.modelPath, "projector", launch.projectors[0])
		params = append(params, "--no-mmproj-offload")
	}

	return params
}

// llamaServerMTPActive reports whether launch args will enable draft-mtp.
// Requires draft_num_predict > 0 so we do not skip mmproj without actually enabling MTP.
func llamaServerMTPActive(config LlamaServerConfig, opts api.Options) bool {
	if opts.DraftNumPredict <= 0 {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(config.SpecType)) {
	case "draft-mtp", "mtp":
		return true
	case "":
		return config.EnableMTP || config.DraftModelPath != ""
	default:
		return false
	}
}

func (launch llamaServerLaunchConfig) mmprojOffloadDisabled() (bool, string) {
	if launch.requiresMMProjGPUOffload() {
		return false, ""
	}
	if launch.forceNoMMProjOffload {
		return true, "startup-oom-retry"
	}
	// Inline multimodal GGUFs (gemma4 e2b/e4b, etc.) pass --mmproj as the same
	// model path. Offloading text + mtmd onto one 16GB card under ghost VRAM
	// SIGKILLs llama-server during bench warmups. Keep projector on CPU unless
	// free VRAM is clearly large or the operator opts in.
	if len(launch.projectors) > 0 && launch.projectors[0] == launch.modelPath {
		if !inlineMMProjGPUOffloadAllowed(launch.gpus) {
			return true, "inline-mmproj"
		}
	}
	return shouldDisableMMProjOffload(launch.opts, launch.gpus, launch.modelLayers, launch.mmprojMemory)
}

func (launch llamaServerLaunchConfig) requiresMMProjGPUOffload() bool {
	// Gemma3n's MobileNetV5 projector silently produces corrupted image
	// embeddings when it runs on the CPU backend, so keep it on the GPU
	// whenever one is in play.
	return launch.modelArch == "gemma3n" && launch.opts.NumGPU != 0 && len(launch.gpus) > 0
}

// inlineMMProjGPUOffloadAllowed reports whether an inline (same-file) mmproj may
// use GPU. Default off below 24 GiB free; override with ZEROLLAMA_INLINE_MMPROJ_OFFLOAD=1.
func inlineMMProjGPUOffloadAllowed(gpus []ml.DeviceInfo) bool {
	v := strings.TrimSpace(os.Getenv("ZEROLLAMA_INLINE_MMPROJ_OFFLOAD"))
	if strings.EqualFold(v, "1") || strings.EqualFold(v, "true") || strings.EqualFold(v, "on") {
		return true
	}
	if strings.EqualFold(v, "0") || strings.EqualFold(v, "false") || strings.EqualFold(v, "off") {
		return false
	}
	const minFree = uint64(24) << 30
	for _, gpu := range gpus {
		if gpu.FreeMemory >= minFree {
			return true
		}
	}
	return false
}

func shouldDisableMMProjOffload(opts api.Options, gpus []ml.DeviceInfo, modelLayers, mmprojMemory uint64) (bool, string) {
	if opts.NumGPU == 0 {
		return true, "cpu-only"
	}
	// Treat >=999 like -1 (all/auto); only real partial pins force projector CPU.
	if opts.NumGPU > 0 && opts.NumGPU < 999 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers {
		return true, "partial-text-offload"
	}

	requiredMemory := mmprojMemory + mmprojOffloadHeadroom

	for _, gpu := range gpus {
		memory := gpu.FreeMemory
		// FreeMemory==0 is common with ghost/driver accounting on 5080 hosts.
		// Falling back to TotalMemory wrongly enables mmproj GPU offload and
		// OOM-kills llama-server (signal: killed) once text weights fill VRAM.
		if memory == 0 {
			return true, "unknown-free-vram"
		}
		if gpu.TotalMemory > 0 && gpu.TotalMemory < memory {
			memory = gpu.TotalMemory
		}
		if memory > 0 && memory < requiredMemory {
			return true, "limited-vram"
		}
	}

	return false, ""
}

func (launch llamaServerLaunchConfig) extraEnvsForStart() map[string]string {
	pad, ok := launch.mmprojFitTargetMiB()
	if !ok {
		return launch.extraEnvs
	}

	if existing, ok := launch.extraEnvs[llamaArgFitTargetEnv]; ok {
		existingTarget, err := strconv.ParseUint(existing, 10, 64)
		if err != nil {
			slog.Warn("invalid llama-server fit target", "env", llamaArgFitTargetEnv, "value", existing, "error", err)
			return launch.extraEnvs
		}

		envs := cloneStringMap(launch.extraEnvs)
		envs[llamaArgFitTargetEnv] = strconv.FormatUint(existingTarget+pad, 10)
		return envs
	}

	if _, ok := os.LookupEnv(llamaArgFitTargetEnv); ok {
		// Preserve an inherited user override. SetupLlamaServerCommandEnv
		// will pass it through unless extraEnvs overrides it.
		return launch.extraEnvs
	}

	envs := cloneStringMap(launch.extraEnvs)
	envs[llamaArgFitTargetEnv] = strconv.FormatUint(pad, 10)
	return envs
}

func (launch llamaServerLaunchConfig) mmprojFitTargetMiB() (uint64, bool) {
	if len(launch.projectors) == 0 || launch.mmprojMemory == 0 {
		return 0, false
	}
	if disable, _ := launch.mmprojOffloadDisabled(); disable {
		return 0, false
	}

	requiredMemory := launch.mmprojMemory + mmprojOffloadHeadroom
	return (requiredMemory + bytesPerMiB - 1) / bytesPerMiB, true
}

// mmprojMemoryRequirement is a stopgap until fit accounts for mmproj memory directly.
func mmprojMemoryRequirement(modelPath string, f *ggml.GGML, projectors []string) (uint64, error) {
	if len(projectors) == 0 {
		return 0, nil
	}

	if projectors[0] == modelPath {
		if f == nil {
			return 0, errors.New("read inline mmproj metadata: missing model metadata")
		}
		var size uint64
		for _, prefix := range []string{"v.", "mm.", "a."} {
			for _, tensor := range f.Tensors().Items(prefix) {
				size += tensor.Size()
			}
		}
		if size == 0 {
			return 0, errors.New("read inline mmproj metadata: no projector tensors found")
		}
		return size, nil
	}

	file, err := os.Open(projectors[0])
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	defer file.Close()

	projector, err := ggml.Decode(file, 1024)
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	var size uint64
	for _, tensor := range projector.Tensors().Items() {
		size += tensor.Size()
	}
	if size == 0 {
		return 0, fmt.Errorf("read mmproj metadata %q: no projector tensors found", projectors[0])
	}
	return size, nil
}

func appendJinjaArgs(params []string, config LlamaServerConfig) []string {
	if config.DisableJinja {
		// Go-rendered chat paths send already-rendered prompts through completion
		// endpoints. Override any GGUF chat template so llama-server startup
		// does not parse an unused model template. llama-server still requires a
		// template name, so chatml is a startup-only placeholder and must not be
		// used for request routing.
		return append(params, "--no-jinja", "--chat-template", "chatml")
	}

	return params
}

func appendContextShiftArgs(params []string, opts api.Options, enabled bool) []string {
	if !enabled {
		return params
	}

	params = append(params, "--context-shift")
	if opts.NumKeep > 0 {
		params = append(params, "--keep", strconv.Itoa(opts.NumKeep))
	}

	return params
}

func isDraftMTPSpec(specType string) bool {
	switch strings.ToLower(strings.TrimSpace(specType)) {
	case "draft-mtp", "mtp":
		return true
	default:
		return false
	}
}

func appendSpeculativeArgs(params []string, serverBin string, config LlamaServerConfig, opts api.Options) []string {
	specType := strings.ToLower(strings.TrimSpace(config.SpecType))
	switch specType {
	case "none", "off", "disabled":
		return params
	case "ngram", "ngram-simple":
		sizeN := config.NgramSizeN
		if sizeN <= 0 {
			sizeN = 12
		}
		sizeM := config.NgramSizeM
		if sizeM <= 0 {
			sizeM = 48
		}
		minHits := config.NgramMinHits
		if minHits <= 0 {
			minHits = 1
		}
		return append(params,
			"--spec-type", "ngram-simple",
			"--spec-ngram-simple-size-n", strconv.Itoa(sizeN),
			"--spec-ngram-simple-size-m", strconv.Itoa(sizeM),
			"--spec-ngram-simple-min-hits", strconv.Itoa(minHits),
		)
	case "dflash", "draft-dflash":
		// CLI token differs by fork: ggml-org uses draft-dflash; eliza/c84
		// vendor builds still advertise plain "dflash".
		if config.DraftModelPath == "" {
			return params
		}
		nMax := opts.DraftNumPredict
		if nMax <= 0 {
			nMax = 4
		}
		cliType := resolveDFlashSpecType(serverBin)
		params = append(params,
			"--spec-type", cliType,
			"--spec-draft-model", config.DraftModelPath,
			"--spec-draft-n-max", strconv.Itoa(nMax),
		)
		params = appendSpecDraftBackendSamplingArg(params, serverBin)
		return appendSpecDmAdaptiveArg(params, serverBin)
	case "draft-eagle3", "eagle3":
		if config.DraftModelPath == "" {
			return params
		}
		nMax := opts.DraftNumPredict
		if nMax <= 0 {
			nMax = 4
		}
		params = append(params,
			"--spec-type", "draft-eagle3",
			"--spec-draft-model", config.DraftModelPath,
			"--spec-draft-n-max", strconv.Itoa(nMax),
		)
		return appendSpecDraftBackendSamplingArg(params, serverBin)
	case "draft-mtp", "mtp":
		return appendMTPDraftArgs(params, serverBin, config, opts)
	case "":
		if config.EnableMTP {
			return appendMTPDraftArgs(params, serverBin, config, opts)
		}
		return params
	default:
		slog.Warn("unknown llama-server spec type; ignoring", "spec_type", config.SpecType)
		return params
	}
}

func appendMTPDraftArgs(params []string, serverBin string, config LlamaServerConfig, opts api.Options) []string {
	if opts.DraftNumPredict <= 0 {
		return params
	}
	spec := strings.ToLower(strings.TrimSpace(config.SpecType))
	explicit := spec == "draft-mtp" || spec == "mtp"
	// Explicit Modelfile/request SpecType, auto-detected embedded MTP, or external draft GGUF.
	if !explicit && !config.EnableMTP && config.DraftModelPath == "" {
		return params
	}

	params = append(params, "--spec-type", "draft-mtp")
	params = append(params, "--spec-draft-n-max", strconv.Itoa(opts.DraftNumPredict))
	// WHY not appendSpecDraftBackendSamplingArg: see appendNoSpecDraftBackendSamplingArg's
	// doc comment. The ggml-org 5f55650a (b10199+1) pin's backend/GPU-side draft sampler
	// is broken for draft-mtp (near-0% acceptance, token salad); force CPU-side draft
	// sampling instead. Confirmed root cause + fix 2026-07-30 (superseded the earlier,
	// disproven --cache-ram 0 hypothesis for this same incident).
	params = appendNoSpecDraftBackendSamplingArg(params, serverBin)
	if config.DraftModelPath != "" {
		params = append(params, "--spec-draft-model", config.DraftModelPath)
	}
	return params
}

// HasMTPDraft reports whether a GGUF bundles embedded multi-token prediction weights.
func HasMTPDraft(f *ggml.GGML) bool {
	return hasMTPDraft(f)
}

func hasMTPDraft(f *ggml.GGML) bool {
	if f.KV().Uint("nextn_predict_layers") > 0 {
		return true
	}
	return hasLegacyQwenMTPDraft(f.KV().Architecture(), f.Tensors().Items("mtp."))
}

func hasLegacyQwenMTPDraft(arch string, tensors []*ggml.Tensor) bool {
	switch arch {
	case "qwen35", "qwen35moe":
		return len(tensors) > 0
	default:
		return false
	}
}

// DisableDraftMTPForArchitecture is true for Qwen3.5/3.6/3.8 hybrid Gated-Delta-Net +
// SWA GGUFs. llama.cpp draft-mtp desyncs after SWA/hybrid cache invalidation and
// emits multilingual token salad (qwen3.6 2026-07-30; qwen3.8:27b 2026-08-24).
// See llama_server_flags.go CAUTION. ngram/eagle3 are unaffected.
func DisableDraftMTPForArchitecture(arch string) bool {
	switch strings.ToLower(strings.TrimSpace(arch)) {
	case "qwen35", "qwen35moe":
		return true
	default:
		return false
	}
}

// NewLlamaServerRunner creates a new llama-server runner that wraps the upstream llama-server binary.
func NewLlamaServerRunner(
	gpus []ml.DeviceInfo,
	modelPath string,
	f *ggml.GGML,
	adapters, projectors []string,
	opts api.Options,
	numParallel int,
	kvCacheType string,
	config LlamaServerConfig,
) (LlamaServer, error) {
	// Check if this is an embedding model
	arch := f.KV().Architecture()
	_, isEmbedding := f.KV()[fmt.Sprintf("%s.pooling_type", arch)]
	// Clef/Strands decision heads post to llama-server /embedding (score_fields or
	// pointer_rows) and need per-token hidden states (--embedding --pooling none).
	// Decision-type GGUFs often omit pooling_type; still force embedding mode.
	if !isEmbedding && ggufNeedsDecisionPoolingNone(f.KV()) {
		isEmbedding = true
	}

	// Older Ollama-format GGUFs store vision tensors (v.*, mm.*) inline in
	// the main model file rather than in a separate projector layer. When
	// the arch has a llama/compat clip handler, we can point --mmproj at
	// the same file and the in-process shim translates the two views.
	//
	// If we auto-enable --mmproj for an arch whose clip handler doesn't
	// exist yet, upstream's clip loader sees un-translated Ollama tensors
	// and aborts model load. So gate on an explicit allowlist that mirrors
	// the compat layer's clip-side coverage in llama/compat/.
	compatClipArches := map[string]bool{
		"gemma3":          true,
		"gemma4":          true,
		"qwen35":          true,
		"qwen35moe":       true,
		"qwen25vl":        true,
		"qwen3vl":         true,
		"qwen3vlmoe":      true,
		"mistral3":        true,
		"deepseekocr":     true,
		"glmocr":          true,
		"llama4":          true,
		"nemotron_h_omni": true,
		// Add entries as llama/compat grows clip handlers.
	}
	if len(projectors) == 0 &&
		len(f.Tensors().Items("v.")) > 0 &&
		compatClipArches[arch] {
		projectors = []string{modelPath}
	}
	mmprojMemory, err := mmprojMemoryRequirement(modelPath, f, projectors)
	if err != nil {
		return nil, err
	}
	if config.DraftModelPath == "" && hasMTPDraft(f) {
		config.EnableMTP = true
	}
	if DisableDraftMTPForArchitecture(f.KV().Architecture()) {
		if config.EnableMTP || isDraftMTPSpec(config.SpecType) {
			slog.Warn("disabling draft-mtp for hybrid SWA/GDN architecture (cache desync / token salad)",
				"arch", f.KV().Architecture(),
				"spec_type", config.SpecType,
			)
		}
		config.EnableMTP = false
		if isDraftMTPSpec(config.SpecType) {
			config.SpecType = ""
		}
	}

	gpuLibs := ml.LibraryPaths(gpus)
	status := NewStatusWriter(os.Stderr)

	// memWriter wraps the status writer and parses buffer size lines from llama-server logs
	memWriter := &memoryParsingWriter{inner: status}

	mediaMarker := newLlamaServerMediaMarker()
	extraEnvs := ml.GetDevicesEnv(gpus)
	serverEnvs := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		serverEnvs[k] = v
	}
	// A see-lane launch hides every card but one. The inherited
	// LLAMA_ARG_DEVICE=CUDA1 then names a device this process cannot see.
	rewriteSingleVisibleDevicePin(serverEnvs, gpus)
	serverEnvs["LLAMA_MEDIA_MARKER"] = mediaMarker
	applyLlamaServerMXFP4CUDAEnv(serverEnvs, f)

	launch := llamaServerLaunchConfig{
		modelPath:    modelPath,
		modelArch:    arch,
		projectors:   slices.Clone(projectors),
		mmprojMemory: mmprojMemory,
		modelLayers:  f.KV().BlockCount() + 1,
		adapters:     slices.Clone(adapters),
		opts:         opts,
		numParallel:  numParallel,
		kvCacheType:  kvCacheType,
		embedding:    isEmbedding,
		config:       config,
		gpus:         slices.Clone(gpus),
		gpuLibs:      slices.Clone(gpuLibs),
		extraEnvs:    cloneStringMap(serverEnvs),
		ggufKV:       f.KV(),
	}
	// L1: apply runtime/configs/gpu/*.json (e.g. rtx-5080) so Phase 17 Go→llama-server
	// shares calibrated -b/-ub/KV/FA/np with the Python runtime path.
	if profile := SelectGpuProfile(gpus); profile != nil {
		ApplyGpuProfileToLaunch(&launch, profile)
		numParallel = launch.numParallel
		opts = launch.opts
		kvCacheType = launch.kvCacheType
	}

	s := &llamaServerRunner{
		client:           newLlamaServerHTTPClient(),
		status:           status,
		options:          opts,
		modelPath:        modelPath,
		mediaMarker:      mediaMarker,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
		gpus:             gpus,
		ggml:             f,
		totalLayers:      f.KV().BlockCount() + 1,
		rawEmbeddings:    legacyEmbeddingsWereRaw(f.KV()),
		sem:              semaphore.NewWeighted(int64(numParallel)),
		launch:           launch,
		output:           memWriter,
	}
	// Point the memory parsing writer at this runner so values are updated as logs stream in
	memWriter.runner = s

	// The process starts in Load, after the requireFull fit check. Starting here
	// would hold VRAM for a probe the scheduler is about to reject.
	return s, nil
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

// ggufIsRerank is true when GGUF pooling_type is RANK (llama.cpp enum 4).
func ggufIsRerank(kv ggml.KV) bool {
	arch := kv.Architecture()
	if _, ok := kv[fmt.Sprintf("%s.pooling_type", arch)]; !ok {
		return false
	}
	return kv.Uint("pooling_type", 0) == 4
}

// ggufIsLaya is true when the GGUF architecture is Laya typed-decisions.
func ggufIsLaya(kv ggml.KV) bool {
	return kv.Architecture() == "laya"
}

// ggufIsClef is true when GGUF metadata marks a Clef joint-head decision model
// ({arch}.decision.type == "clef"), including synth lab grafts.
func ggufIsClef(kv ggml.KV) bool {
	return ggufDecisionType(kv) == "clef"
}

// ggufNeedsDecisionPoolingNone is true for Clef/Strands heads that need
// per-token hidden states (--embedding --pooling none).
func ggufNeedsDecisionPoolingNone(kv ggml.KV) bool {
	switch ggufDecisionType(kv) {
	case "clef", "strands":
		return true
	default:
		return false
	}
}

func ggufDecisionType(kv ggml.KV) string {
	if kv == nil {
		return ""
	}
	arch := kv.Architecture()
	if arch == "" || arch == "unknown" {
		return ""
	}
	// KV.String prefixes arch for bare keys — do not pass "{arch}.decision.type".
	return strings.ToLower(strings.TrimSpace(kv.String("decision.type", "")))
}

func legacyEmbeddingsWereRaw(kv ggml.KV) bool {
	arch := kv.Architecture()
	if _, ok := kv[fmt.Sprintf("%s.pooling_type", arch)]; !ok {
		return false
	}

	// Legacy /api/embeddings returned runner output, so preserve only old raw embed paths.
	switch arch {
	case "bert":
		if kv.String("tokenizer.ggml.model", "bert") != "bert" {
			return true
		}
		return !kv.Bool("normalize_embeddings", true)
	case "nomic-bert", "nomic-bert-moe":
		return !kv.Bool("normalize_embeddings", false)
	case "gemma3", "gemma-embedding", "qwen3":
		return false
	default:
		return false
	}
}

func (s *llamaServerRunner) startProcess() error {
	cmd, port, err := startLlamaServer(s.launch, s.output)
	if err != nil {
		return err
	}

	s.cmd = cmd
	s.port = port
	s.done = make(chan struct{})
	s.doneErr = nil
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	if exe, err := FindLlamaServer(); err == nil {
		s.serverBinPath = exe
		if st, err := os.Stat(exe); err == nil {
			s.serverBinModTime = st.ModTime()
		}
	}

	// Reap subprocess when it exits.
	go func(cmd *exec.Cmd, done chan struct{}) {
		err := cmd.Wait()
		s.doneErr = err
		if msg := s.lastErrMsg(); err != nil && msg != "" {
			slog.Error("llama-server terminated", "error", err, "exit", ExitStatusFromError(err))
			s.doneErr = errors.New(msg)
		}
		close(done)
	}(s.cmd, s.done)

	return nil
}

func qwenVLServerArgs(modelArch string) []string {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe":
		// Upstream mtmd warns that Qwen-VL needs at least 1024 image tokens for
		// correct grounding/counting behavior; the GGUF metadata default is too low.
		return []string{"--image-min-tokens", "1024"}
	default:
		return nil
	}
}

// Load waits for llama-server to finish loading the model. llama-server loads
// the model at startup and auto-detects GPU layers, so this just waits for
// health to report ready. The scheduler handles full-fit preflight for
// llama-server before this point.
func (s *llamaServerRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	slog.Info("loading model via llama-server", "model", s.modelPath, "require_full", requireFull)

	// The scheduler calls Load(requireFull=true) as a fit probe beside a resident
	// model. Starting anyway and returning nil told it the second model fit.
	if requireFull && !s.fullOffloadFits(gpus) {
		slog.Info("llama-server does not fully fit; asking scheduler to evict", "model", s.modelPath)
		return nil, ErrLoadRequiredFull
	}
	if s.cmd == nil {
		if err := s.startProcess(); err != nil {
			msg := s.lastErrMsg()
			return nil, fmt.Errorf("error starting llama-server: %v %s", err, msg)
		}
	}

	if err := s.WaitUntilRunning(ctx); err != nil {
		retried, retryErr := s.retryWithMMProjCPUOffload(err)
		if retryErr != nil {
			return nil, retryErr
		}
		if !retried {
			return nil, err
		}
		if err := s.WaitUntilRunning(ctx); err != nil {
			return nil, fmt.Errorf("llama-server startup failed after projector CPU offload retry: %w", err)
		}
	}

	// Verify that buffer size parsing captured GPU allocations.
	// If parsing failed (e.g., llama-server log format changed), warn so the
	// issue is visible in logs when users report problems.
	if len(s.gpus) > 0 && !s.hasParsedVRAM() {
		slog.Warn("llama-server VRAM tracking: no per-device buffer sizes were parsed from "+
			"llama-server logs. VRAM accounting will be inaccurate. This may indicate a "+
			"change in llama-server's log format — check for 'buffer size' lines in the output.",
			"model", s.modelPath, "gpus", len(s.gpus))
	}

	return llamaServerReportedDevices(gpus, s.options.MainGPU, s.launch.config.SingleGPU), nil
}

func (s *llamaServerRunner) retryWithMMProjCPUOffload(loadErr error) (bool, error) {
	if !s.shouldRetryMMProjCPUOffload(loadErr) {
		return false, nil
	}

	slog.Warn("llama-server startup failed with projector GPU offload; retrying with projector CPU offload", "model", s.modelPath, "error", loadErr)
	s.mmprojOffloadOOMRetried = true
	s.launch.forceNoMMProjOffload = true

	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error stopping failed process: %v", loadErr, err)
	}
	s.resetLoadAccounting()

	if err := s.startProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error starting retry: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) shouldRetryMMProjCPUOffload(err error) bool {
	if err == nil || s.mmprojOffloadOOMRetried || len(s.launch.projectors) == 0 {
		return false
	}
	// Kernel SIGKILL during load usually means CUDA OOM without a cudaMalloc
	// log line — treat like OOM so we retry with --no-mmproj-offload.
	if !IsOutOfMemory(err) && !isLlamaServerLikelyVRAMKill(err) {
		return false
	}
	if s.launch.requiresMMProjGPUOffload() {
		return false
	}
	// llama-server --fit can select a text-layer placement that fits before
	// mtmd/CLIP allocates the multimodal projector. Retry once with the
	// projector on CPU so the scheduler can keep the text model placement.
	disabled, _ := s.launch.mmprojOffloadDisabled()
	return !disabled
}

// isLlamaServerLikelyVRAMKill reports startup deaths that look like OOM kills
// (no cudaMalloc message). Used for mmproj CPU-offload retry only.
func isLlamaServerLikelyVRAMKill(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "signal: killed") ||
		strings.Contains(msg, "sys=9") ||
		strings.Contains(msg, "killed: 9")
}

func (s *llamaServerRunner) resetLoadAccounting() {
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()

	s.memTotal = 0
	s.memGPU = 0
	s.memModelFileBacked = 0
	s.memCPUMappedModel = 0
	s.gpuLayers = 0
	s.gpuLayerOverflow = 0
	for k := range s.vramByDevice {
		delete(s.vramByDevice, k)
	}
	for k := range s.systemFreeAtLoad {
		delete(s.systemFreeAtLoad, k)
	}
	if s.status != nil {
		s.status.SetLastError("")
	}
}

func (s *llamaServerRunner) hasParsedVRAM() bool {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	return len(s.vramByDevice) > 0
}

func (s *llamaServerRunner) startLoadTracking(t time.Time) {
	if s == nil {
		return
	}
	s.loadTracking.Store(true)
	s.noteLoadActivity(t)
}

func (s *llamaServerRunner) stopLoadTracking() {
	if s == nil {
		return
	}
	s.loadTracking.Store(false)
}

func (s *llamaServerRunner) noteLoadActivity(t time.Time) {
	if s == nil || t.IsZero() {
		return
	}
	if !s.loadTracking.Load() {
		return
	}

	ns := t.UnixNano()
	for {
		prev := s.loadActivity.Load()
		if ns <= prev {
			return
		}
		if s.loadActivity.CompareAndSwap(prev, ns) {
			return
		}
	}
}

func (s *llamaServerRunner) lastLoadActivity() time.Time {
	if s == nil {
		return time.Time{}
	}
	if ns := s.loadActivity.Load(); ns > 0 {
		return time.Unix(0, ns)
	}
	return time.Time{}
}

// getServerStatus checks llama-server's /health endpoint.
// llama-server returns {"status":"ok"}, {"status":"loading model"}, or {"status":"error"}.
func (s *llamaServerRunner) getServerStatus(ctx context.Context) (ServerStatus, error) {
	if s.cmd.ProcessState != nil {
		msg := s.lastErrMsg()
		if s.cmd.ProcessState.ExitCode() == -1 {
			slog.Warn("llama-server process no longer running", "sys", s.cmd.ProcessState.Sys(), "string", s.cmd.ProcessState)
		}
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", s.port), nil)
	if err != nil {
		return ServerStatusError, fmt.Errorf("error creating health request: %v", err)
	}

	resp, err := s.httpClient().Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return ServerStatusNotResponding, errors.New("server not responding")
		}
		if strings.Contains(err.Error(), "connection refused") {
			return ServerStatusNotResponding, errors.New("connection refused")
		}
		return ServerStatusError, fmt.Errorf("health resp: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return ServerStatusError, fmt.Errorf("read health response: %w", err)
	}

	// llama-server returns {"status":"ok"}, {"status":"loading model"}, {"status":"error", ...}
	var result struct {
		Status string `json:"status"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return ServerStatusError, fmt.Errorf("health unmarshal: %w", err)
	}

	switch result.Status {
	case "ok":
		return ServerStatusReady, nil
	case "loading model":
		return ServerStatusLoadingModel, nil
	case "no slot available":
		return ServerStatusNoSlotsAvailable, nil
	default:
		if result.Error != nil {
			switch strings.ToLower(strings.TrimSpace(result.Error.Message)) {
			case "loading model":
				return ServerStatusLoadingModel, nil
			case "no slot available":
				return ServerStatusNoSlotsAvailable, nil
			}
		}
		return ServerStatusError, fmt.Errorf("llama-server error: %s", string(body))
	}
}

func (s *llamaServerRunner) getServerStatusRetry(ctx context.Context) (ServerStatus, error) {
	var retries int
	for {
		status, err := s.getServerStatus(ctx)
		if err != nil {
			return status, err
		}
		if status == ServerStatusNoSlotsAvailable {
			if retries >= 10 {
				return status, fmt.Errorf("no slots available after %d retries", retries)
			}
			time.Sleep(5 * time.Millisecond)
			retries++
			continue
		}
		return status, nil
	}
}

func (s *llamaServerRunner) Ping(ctx context.Context) error {
	_, err := s.getServerStatus(ctx)
	if err != nil {
		slog.Debug("llama-server unhealthy", "error", err)
	}
	return err
}

func (s *llamaServerRunner) WaitUntilRunning(ctx context.Context) error {
	s.startLoadTracking(time.Now())
	defer s.stopLoadTracking()

	stallTimeout := envconfig.LoadTimeout()
	lastActivity := s.lastLoadActivity()
	if lastActivity.IsZero() {
		lastActivity = s.loadStart
	}
	if lastActivity.IsZero() {
		lastActivity = time.Now()
	}
	loadDeadline := lastActivity.Add(stallTimeout)

	slog.Info("waiting for llama-server to start responding")
	var lastStatus ServerStatus = -1

	for {
		select {
		case <-ctx.Done():
			slog.Warn("client connection closed before llama-server finished loading, aborting load")
			return fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
		case <-s.done:
			if msg := s.lastErrMsg(); msg != "" {
				if s.doneErr == nil {
					return fmt.Errorf("llama-server process has terminated: %s", msg)
				}
				if s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0 {
					return fmt.Errorf("llama-server process has terminated: %s: %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
				}
				if exit := ExitStatusFromError(s.doneErr); exit.Known() {
					return fmt.Errorf("llama-server process has terminated: %s: %s", exit, msg)
				}
				return fmt.Errorf("llama-server process has terminated: %w: %s", s.doneErr, msg)
			}
			if s.doneErr == nil {
				if s.cmd != nil && s.cmd.ProcessState != nil {
					return fmt.Errorf("llama-server process has terminated: %s", ExitStatus(s.cmd.ProcessState.ExitCode()))
				}
				return errors.New("llama-server process has terminated")
			}
			if exit := ExitStatusFromError(s.doneErr); exit.Known() {
				return fmt.Errorf("llama-server process has terminated: %s", exit)
			}
			return fmt.Errorf("llama-server process has terminated: %w", s.doneErr)
		default:
		}

		if activity := s.lastLoadActivity(); activity.After(lastActivity) {
			lastActivity = activity
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		if time.Now().After(loadDeadline) {
			msg := s.lastErrMsg()
			return fmt.Errorf("timed out waiting for llama-server to start - %s", msg)
		}

		if s.cmd.ProcessState != nil {
			msg := s.lastErrMsg()
			return fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
		}

		pollCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		status, statusErr := s.getServerStatus(pollCtx)
		cancel()

		statusChanged := lastStatus != status
		if statusChanged && status != ServerStatusReady {
			slog.Info("waiting for llama-server to become available", "status", status)
		}
		if statusChanged && status == ServerStatusLoadingModel {
			lastActivity = time.Now()
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		switch status {
		case ServerStatusReady:
			if s.status != nil {
				s.status.SetLastError("")
			}
			slog.Info(fmt.Sprintf("llama-server started in %0.2f seconds", time.Since(s.loadStart).Seconds()))
			return nil
		case ServerStatusError:
			msg := s.lastErrMsg()
			if isRecoverableOutOfMemoryMessage(msg) || isRecoverableOutOfMemory(statusErr) {
				lastStatus = status
				time.Sleep(time.Millisecond * 250)
				continue
			}
			if IsOutOfMemoryMessage(msg) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %s", msg)
			}
			if IsOutOfMemory(statusErr) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %w", statusErr)
			}
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		default:
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		}
	}
}

func (s *llamaServerRunner) lastErrMsg() string {
	if s.status == nil {
		return ""
	}
	return s.status.LastError()
}

func (s *llamaServerRunner) Close() error {
	return s.stopProcess()
}

func (s *llamaServerRunner) stopProcess() error {
	if s.cmd != nil && s.cmd.Process != nil {
		if s.cmd.ProcessState != nil {
			return nil
		}
		slog.Debug("stopping llama-server", "pid", s.Pid())
		if err := s.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return err
		}
		if s.done != nil {
			slog.Debug("waiting for llama-server to exit", "pid", s.Pid())
			<-s.done
		}
		slog.Debug("llama-server stopped", "pid", s.Pid())
	}
	return nil
}

// GetDeviceInfos returns device info for GPUs used by this runner, with FreeMemory
// updated to reflect actual usage. Uses the minimum of:
//   - Our accounting: TotalMemory minus tracked VRAM allocations
//   - System-reported: free VRAM from llama-server at load time minus our allocations
//
// The min-of-two approach handles both our own usage (accurate) and external
// consumers (system-reported, may be optimistic on some platforms).
func (s *llamaServerRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if len(s.gpus) == 0 {
		return nil
	}
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	infos := make([]ml.DeviceInfo, len(s.gpus))
	for i, gpu := range s.gpus {
		infos[i] = gpu
		used := s.vramByDevice[gpu.Name]

		// Our accounting: total minus what we allocated
		var accountedFree uint64
		if used < gpu.TotalMemory {
			accountedFree = gpu.TotalMemory - used
		}

		// System-reported: what the GPU said was free at load time, minus what
		// we've allocated since. This captures external consumers on platforms
		// where the driver reports accurately.
		systemFree := accountedFree // default to our accounting
		if sysFree, ok := s.systemFreeAtLoad[gpu.Name]; ok {
			if used < sysFree {
				systemFree = sysFree - used
			} else {
				systemFree = 0
			}
		}

		// Take the minimum — never optimistic
		infos[i].FreeMemory = min(accountedFree, systemFree)
	}
	return infos
}

// MemorySize returns total and GPU memory usage parsed from llama-server's
// post-load log output. Full model-layer offload is reported as 100% GPU.
func (s *llamaServerRunner) MemorySize() (total, vram uint64) {
	s.memoryMu.RLock()
	memTotal := s.memTotal
	memGPU := s.memGPU
	memModelFileBacked := s.memModelFileBacked
	memCPUMappedModel := s.memCPUMappedModel
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	gpuLayerOverflow := s.gpuLayerOverflow
	s.memoryMu.RUnlock()

	if memTotal > 0 {
		total, vram = memTotal, memGPU
		if memCPUMappedModel > 0 {
			if info, err := os.Stat(s.modelPath); err == nil && memModelFileBacked > uint64(info.Size()) {
				total -= min(memCPUMappedModel, memModelFileBacked-uint64(info.Size()))
			}
		}
		if totalLayers > 0 && gpuLayers >= totalLayers && gpuLayerOverflow == 0 {
			total = vram
		}
		return total, vram
	}
	// Fallback: use model file size as a rough proxy
	slog.Debug("llama-server buffer sizes not available, falling back to file size estimate", "model", s.modelPath)
	if info, err := os.Stat(s.modelPath); err == nil {
		total = uint64(info.Size())
		vram = total
	}
	return total, vram
}

// fullOffloadFits reports whether PredictServerVRAM fits in free device memory.
// No devices means CPU-only; there is nothing to evict for a GPU fit.
func (s *llamaServerRunner) fullOffloadFits(gpus []ml.DeviceInfo) bool {
	if s == nil || len(gpus) == 0 || s.ggml == nil {
		return true
	}
	numCtx := s.options.NumCtx
	if numCtx <= 0 {
		numCtx = 4096
	}
	need := PredictServerVRAM(s.modelPath, s.ggml, numCtx, s.launch.kvCacheType)
	if need == 0 {
		return true
	}
	np := s.launch.numParallel
	if np > 1 {
		var weights uint64
		if info, err := os.Stat(s.modelPath); err == nil {
			weights = uint64(info.Size())
		}
		if need > weights {
			need += (need - weights) * uint64(np-1)
		}
	}
	var free uint64
	for _, g := range gpus {
		avail := g.FreeMemory
		reserve := envconfig.GpuOverhead() + g.MinimumMemory()
		if avail > reserve {
			avail -= reserve
		} else {
			avail = 0
		}
		free += avail
	}
	return OffloadFits(need, free)
}

// PredictServerVRAM estimates VRAM usage for a model without spawning llama-server.
// Uses model file size as a proxy for weights plus a rough KV cache estimate.
// This is intentionally conservative — it overestimates to avoid VRAM contention.
func PredictServerVRAM(modelPath string, f *ggml.GGML, numCtx int, kvType string) uint64 {
	var weights uint64
	if info, err := os.Stat(modelPath); err == nil {
		weights = uint64(info.Size())
	}

	// KV cache: 2 (K+V) * layers * kv_heads * head_dim * context, times the
	// element width. f16 is 2 bytes. A quantized cache is smaller, and treating
	// it as f16 asks the scheduler to evict a model that would have fit.
	layers := f.KV().BlockCount()
	kvHeads := f.KV().HeadCountKVMin()
	if kvHeads == 0 {
		kvHeads = 1
	}
	headDim := uint64(0)
	if f.KV().HeadCountMax() > 0 {
		headDim = f.KV().EmbeddingLength() / f.KV().HeadCountMax()
	}
	elements := 2 * layers * kvHeads * headDim * uint64(numCtx)
	return weights + kvCacheBytes(elements, kvType)
}

// kvCacheBytes is elements times the ggml block size. The numerator is bytes
// per 32 values (f16 = 64). Unknown types stay at f16 so the estimate does not
// undershoot a cache we cannot name.
func kvCacheBytes(elements uint64, kind string) uint64 {
	per32 := uint64(64)
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case "f32":
		per32 = 128
	case "q8_0":
		per32 = 34
	case "q5_1":
		per32 = 24
	case "q5_0":
		per32 = 22
	case "q4_1":
		per32 = 20
	case "q4_0", "iq4_nl":
		per32 = 18
	}
	return elements * per32 / 32
}

// memoryParsingWriter wraps an io.Writer and parses llama-server log output
// for buffer size lines. It updates the runner's per-device VRAM tracking.
//
// Parsed line formats (all backends):
//
//	CUDA0 model buffer size =   852.89 MiB
//	CUDA0 KV buffer size =  1920.00 MiB
//	CUDA0 compute buffer size =   378.04 MiB
//	CPU_Mapped model buffer size =   308.23 MiB
//	CUDA_Host compute buffer size =   268.05 MiB
//	MTL0_Mapped model buffer size =  1918.35 MiB
//	ROCm0 model buffer size =  1918.35 MiB
type memoryParsingWriter struct {
	inner   io.Writer
	runner  *llamaServerRunner
	buffers map[memoryBufferKey]memoryBuffer
}

type memoryBufferKey struct {
	component string
	backend   string
	kind      string
}

type memoryBuffer struct {
	bytes uint64
}

// deviceFreeRegex matches per-device free VRAM reported at model load time:
//
//	using device CUDA0 (NVIDIA GeForce RTX 4060 Ti) (0000:01:00.0) - 15221 MiB free
//	using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free
//	using device ROCm0 (AMD Radeon RX 6800) (0000:06:00.0) - 16196 MiB free
var deviceFreeRegex = regexp.MustCompile(`using device (\S+)\s+\(.*\)\s+-\s+(\d+)\s+MiB free`)

// bufferSizeRegex matches llama-server buffer size lines and captures the
// component so repeated fit/probe values can be replaced by the final load.
var bufferSizeRegex = regexp.MustCompile(`(?m)(?:^|\n)[^\n:]*?([A-Za-z_][A-Za-z0-9_]*):\s+(\S+)\s+(model|KV|compute|output|RS)\s+buffer size\s*=\s*([\d.]+)\s*MiB`)

var (
	offloadedLayersRegex      = regexp.MustCompile(`offloaded\s+(\d+)/(\d+)\s+layers to GPU`)
	fitOverflowingLayersRegex = regexp.MustCompile(`common_params_fit_impl:\s+-\s+.+:\s+\d+\s+layers\s+\(\s*(\d+)\s+overflowing\)`)
)

// isGPUBuffer returns true if the backend buffer name represents GPU memory.
// CPU, BLAS, and host-pinned buffers (*_Host) are not GPU memory.
// Device-mapped buffers (e.g., MTL0_Mapped) ARE GPU memory — they're model
// weights in device-accessible memory. Only CPU_Mapped is CPU memory.
func isGPUBuffer(name string) bool {
	if name == "CPU" || name == "BLAS" || strings.HasPrefix(name, "CPU_") {
		return false
	}
	if strings.HasSuffix(name, "_Host") {
		return false
	}
	return true
}

// deviceName returns the base device name for per-device VRAM tracking.
// Strips suffixes like _Mapped, _REPACK so that e.g. "MTL0_Mapped" is
// tracked under "MTL0" alongside "MTL0 KV buffer" and "MTL0 compute buffer".
func deviceName(backendName string) string {
	for _, suffix := range []string{"_Mapped", "_REPACK", "_Private"} {
		if strings.HasSuffix(backendName, suffix) {
			return strings.TrimSuffix(backendName, suffix)
		}
	}
	return backendName
}

func (w *memoryParsingWriter) Write(b []byte) (int, error) {
	if w.runner != nil {
		if len(b) > 0 && w.runner.loadTracking.Load() {
			w.runner.noteLoadActivity(time.Now())
		}

		func() {
			w.runner.memoryMu.Lock()
			defer w.runner.memoryMu.Unlock()

			if match := deviceFreeRegex.FindSubmatch(b); match != nil {
				devName := string(match[1])
				if mib, err := strconv.ParseUint(string(match[2]), 10, 64); err == nil {
					w.runner.systemFreeAtLoad[devName] = mib * 1024 * 1024
				}
			}
			for _, match := range offloadedLayersRegex.FindAllSubmatch(b, -1) {
				loaded, loadedErr := strconv.ParseUint(string(match[1]), 10, 64)
				total, totalErr := strconv.ParseUint(string(match[2]), 10, 64)
				if loadedErr == nil && totalErr == nil {
					w.runner.gpuLayers = loaded
					w.runner.totalLayers = total
				}
			}
			for _, match := range fitOverflowingLayersRegex.FindAllSubmatch(b, -1) {
				overflowing, err := strconv.ParseUint(string(match[1]), 10, 64)
				if err == nil && overflowing > 0 {
					w.runner.gpuLayerOverflow += int(overflowing)
				}
			}
			for _, match := range bufferSizeRegex.FindAllSubmatch(b, -1) {
				backendName := string(match[2])
				if mib, err := strconv.ParseFloat(string(match[4]), 64); err == nil {
					if w.buffers == nil {
						w.buffers = make(map[memoryBufferKey]memoryBuffer)
					}
					w.buffers[memoryBufferKey{
						component: string(match[1]),
						backend:   backendName,
						kind:      string(match[3]),
					}] = memoryBuffer{bytes: uint64(mib * 1024 * 1024)}
					w.updateRunnerMemoryLocked()
				}
			}
		}()
	}
	return w.inner.Write(b)
}

func (w *memoryParsingWriter) updateRunnerMemoryLocked() {
	var total, gpu, modelFileBacked, cpuMappedModel uint64
	byDevice := make(map[string]uint64)

	for key, buffer := range w.buffers {
		total += buffer.bytes
		if key.kind == "model" {
			onGPU := isGPUBuffer(key.backend)
			mmapBacked := strings.HasSuffix(key.backend, "_Mapped")
			if onGPU || mmapBacked {
				modelFileBacked += buffer.bytes
			}
			if !onGPU && mmapBacked {
				cpuMappedModel += buffer.bytes
			}
		}
		if isGPUBuffer(key.backend) {
			gpu += buffer.bytes
			byDevice[deviceName(key.backend)] += buffer.bytes
		}
	}

	w.runner.memTotal = total
	w.runner.memGPU = gpu
	w.runner.memModelFileBacked = modelFileBacked
	w.runner.memCPUMappedModel = cpuMappedModel
	w.runner.vramByDevice = byDevice
}

// VRAMByGPU returns the VRAM used by this runner on the specified device.
// The values are parsed from llama-server's buffer size log output during model load
// (model tensors + KV cache + compute buffers).
func (s *llamaServerRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	// Map DeviceID to the log device name used by llama-server.
	// Discovery stores the device name (e.g., "CUDA0", "ROCm0", "MTL0") from
	// --list-devices stdout, which matches the buffer log prefix.
	for _, gpu := range s.gpus {
		if gpu.DeviceID == id {
			return s.vramByDevice[gpu.Name]
		}
	}
	return 0
}
