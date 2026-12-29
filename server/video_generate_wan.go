// Wan video generation backend: profile matchers, plan validation, VRAM/mmgp knobs,
// and run_script payload builders (Wan 2.1, Wan 2.2 TI2V, Animate-14B, Animate-2, Dancer, video-c).
package server

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

const (
	wanProfile21T2V13B        = "wan2.1-t2v-1.3b"
	wanProfile22TI2V5B        = "wan2.2-ti2v-5b"
	wanProfile22Animate14B    = "wan2.2-animate-14b"
	wanProfile22Animate2_14B  = "wan2.2-animate-2-14b"
	wanProfileDancer14B       = "wan-dancer-14b"
	wanAnimateDefaultFPS      = 30
	wanAnimateDefaultMaxSec   = 5
	wanAnimateMaxSecondsCap   = 15
	wanAnimateMinHostGiB      = 24
	wanAnimateTimeoutSec      = 7200
	wanAnimate2DefaultFPS     = 24
	wanAnimate2DefaultGuide   = 3.0
	wanAnimate2MinHostGiB     = 64 // box class (installed RAM)
	wanAnimate2MinFreeHostGiB = 40 // free for ~30.5 GiB CPU state-dict + headroom
	wanAnimate2MinGPUGiB      = 80
	wanAnimate2MinGPUs        = 2 // published 2×A800 @480p; one card is unsharded load
	wanAnimate2MinGPUs720p    = 8
	wanAnimate2MaxArea2GPU    = 832 * 480 // 2×A800 480p ceiling from upstream README
	wanAnimate2TimeoutSec     = 7200
	wanDancerDefaultMaxSec    = 60
	wanDancerMaxSecondsCap    = 90
	wanDancerMinSeconds       = 5 // one local window is 149 frames @ 30fps
	wanDancerMinHostGiB       = 512
	wanDancerMinFreeHostGiB   = 448
	wanDancerMinGPUGiB        = 80
	wanDancerExactGPUs        = 8
	wanDancerGlobalSteps      = 48
	wanDancerLocalSteps       = 24
	wanDancerCfgScale         = 5
	wanDancerTimeoutSec       = 14400
	ltxProfile13BDistill      = "ltxv-13b-distilled"
	wan22MaxFrames16g         = 81
)

func isWanTI2VProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanAnimateFamilyProfile(p) {
		return false
	}
	return p == wanProfile22TI2V5B || (strings.HasPrefix(p, "wan") && strings.Contains(p, "ti2v"))
}

// isWanAnimateProfile is Wan2.2-Animate-14B (pose preprocess + generate.py animate-14B).
func isWanAnimateProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22Animate14B
}

// isWanAnimate2Profile is Wan2.2-Animate-2-14B CUDA (Wan-Animate-2 demo; no pose preprocess).
// The Darwin MLX tag is isWanAnimate2MLXProfile — keep it out of this matcher.
func isWanAnimate2Profile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanAnimate2MLXProfile(p) {
		return false
	}
	return p == wanProfile22Animate2_14B || strings.HasPrefix(p, "wan2.2-animate-2")
}

// isWanDancerProfile is Wan-Dancer-14B (music-to-dance; global then local torchrun).
func isWanDancerProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfileDancer14B || strings.HasPrefix(p, "wan-dancer")
}

// isWanAnimateFamilyProfile covers Animate-14B and Animate-2 (CUDA + MLX) media contracts.
func isWanAnimateFamilyProfile(profile string) bool {
	return isWanAnimateProfile(profile) || isWanAnimate2Profile(profile) || isWanAnimate2MLXProfile(profile)
}

func validateWanKeyframes(profile string, labels []string) error {
	if len(labels) == 0 {
		return nil
	}
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanDancerProfile(p) {
		return errors.New("keyframes are not supported for wan-dancer-14b; use options.reference_image and options.music")
	}
	if isWanAnimateFamilyProfile(p) {
		return errors.New("keyframes are not supported for wan animate profiles; use options.reference_image and options.driving_video")
	}
	if isWanA14BMLXProfile(p) || isWanA14BT2VCudaProfile(p) || isHunyuan15T2VCudaProfile(p) || isHunyuan15MLXProfile(p) {
		return fmt.Errorf("keyframes are not supported for %s (text-to-video)", profile)
	}
	if isWanA14BI2VProfile(p) {
		if len(labels) != 1 {
			return errors.New("wan2.2-i2v-a14b accepts a single keyframe still (or options.reference_image)")
		}
		return nil
	}
	if isHunyuan15I2VProfile(p) {
		if len(labels) != 1 {
			return errors.New("hunyuanvideo-1.5-i2v accepts a single keyframe still (or options.reference_image)")
		}
		return nil
	}
	if isWanTI2VProfile(p) {
		return nil
	}
	// WHY: wan2.1-t2v has no start-image path; keyframes would be silently ignored otherwise.
	return fmt.Errorf("keyframes require a TI2V profile (e.g. wan2.2-ti2v-5b); %q is text-to-video only", profile)
}

func validateWanAnimatePlan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan2.2-animate-14b; use options.reference_image and options.driving_video")
		}
	}
	mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode")))
	if mode == "" {
		mode = "animation"
	}
	if mode != "animation" && mode != "replacement" {
		return fmt.Errorf("options.animate_mode must be \"animation\" or \"replacement\" (got %q)", mode)
	}
	if cfg.Frames > 0 && cfg.Frames%4 != 1 {
		return fmt.Errorf("options.frames must be 4n+1 for animate (got %d; default 77)", cfg.Frames)
	}
	refert := 1
	if opts != nil {
		if v, ok := opts["refert_num"]; ok {
			refert = intFromAny(v, 1)
		}
	}
	if refert != 1 && refert != 5 {
		return fmt.Errorf("options.refert_num must be 1 or 5 (got %d)", refert)
	}
	if err := validateWanAnimateMaxSeconds(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan2.2-animate-14b requires CUDA; Darwin/Metal is not supported")
	}
	return nil
}

func validateWanAnimateMaxSeconds(opts map[string]any) error {
	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		return fmt.Errorf("options.max_seconds must be positive (got %d)", maxSec)
	}
	if maxSec > wanAnimateMaxSecondsCap {
		return fmt.Errorf("options.max_seconds must be <= %d (got %d); long driving clips pin the GPU for many 14B windows", wanAnimateMaxSecondsCap, maxSec)
	}
	return nil
}

func validateWanAnimate2Plan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan2.2-animate-2-14b; use options.reference_image and options.driving_video")
		}
		if mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode"))); mode != "" {
			return errors.New("options.animate_mode is not used for wan2.2-animate-2-14b")
		}
		if _, ok := opts["refert_num"]; ok {
			return errors.New("options.refert_num is not used for wan2.2-animate-2-14b")
		}
	}
	if err := validateWanAnimateMaxSeconds(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan2.2-animate-2-14b requires CUDA; Darwin/Metal is not supported")
	}
	w, h := parseWxH(cfg.Size)
	gpus, _ := wanAnimate2GPUInventory()
	return wanAnimate2SizeOK(gpus, w, h)
}

// wanAnimate2SizeOK enforces the published multi-GPU recipes (2×A800 ≤480p, 8×A800 @720p).
// Pure helper so tests cover it without Darwin short-circuiting validateWanAnimate2Plan.
func wanAnimate2SizeOK(gpus, w, h int) error {
	if gpus <= 0 {
		return nil // GPU presence/VRAM is admit (503); size gate needs a count
	}
	if gpus < wanAnimate2MinGPUs {
		return fmt.Errorf("wan2.2-animate-2-14b needs ≥%d GPUs (published 2×A800 @480p / 8×A800 @720p); got %d — a single card materializes the unsharded DiT", wanAnimate2MinGPUs, gpus)
	}
	area := w * h
	if gpus < wanAnimate2MinGPUs720p && area > wanAnimate2MaxArea2GPU {
		return fmt.Errorf("wan2.2-animate-2-14b with %d GPU(s) is limited to ≤832x480 (2×A800 480p recipe); got %dx%d — use 8+ GPUs for 720p or lower size", gpus, w, h)
	}
	return nil
}

func validateWanDancerPlan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan-dancer-14b; use options.reference_image and options.music")
		}
		if mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode"))); mode != "" {
			return errors.New("options.animate_mode is not used for wan-dancer-14b")
		}
		if _, ok := opts["refert_num"]; ok {
			return errors.New("options.refert_num is not used for wan-dancer-14b")
		}
		if _, ok := opts["driving_video"]; ok {
			return errors.New("options.driving_video is not used for wan-dancer-14b; use options.music")
		}
	}
	if err := validateWanDancerMaxSeconds(opts); err != nil {
		return err
	}
	if err := validateWanDancerDanceStyle(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan-dancer-14b requires CUDA; Darwin/Metal is not supported")
	}
	// Exact world_size==8 is a client/config error (400); VRAM class is admit (503).
	gpus, _ := wanDancerGPUInventory()
	if gpus != wanDancerExactGPUs {
		return fmt.Errorf("wan-dancer-14b requires exactly %d CUDA GPUs (published 8×A800; global stage asserts world_size==8); got %d", wanDancerExactGPUs, gpus)
	}
	_ = cfg
	return nil
}

func validateWanDancerMaxSeconds(opts map[string]any) error {
	maxSec := wanDancerDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanDancerDefaultMaxSec)
		}
	}
	if maxSec < wanDancerMinSeconds {
		return fmt.Errorf("options.max_seconds must be ≥%d (one local window is 149 frames @ 30fps; got %d)", wanDancerMinSeconds, maxSec)
	}
	if maxSec > wanDancerMaxSecondsCap {
		return fmt.Errorf("options.max_seconds must be ≤%d (got %d)", wanDancerMaxSecondsCap, maxSec)
	}
	return nil
}

var wanDancerDanceStyles = map[string]struct{}{
	"kpop": {}, "chinese": {}, "street": {}, "tap": {}, "latin": {},
}

func validateWanDancerDanceStyle(opts map[string]any) error {
	style := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "dance_style")))
	if style == "" {
		return nil
	}
	if _, ok := wanDancerDanceStyles[style]; !ok {
		return fmt.Errorf("options.dance_style must be kpop, chinese, street, tap, or latin (got %q)", style)
	}
	return nil
}

// applyWan16gVRAMDefaults forces T5-on-CPU and weight offload on 16g GPUs.
// Without t5_cpu, Wan moves T5-XXL to CUDA after loading DiT and OOMs on ~16GB cards.
func applyWan16gVRAMDefaults(cfg *model.VideoGenerationConfig) {
	if cfg.VRAMTier != "16g" {
		return
	}
	if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(cfg.Profile)), "wan") {
		return
	}
	cfg.T5CPU = true
	cfg.OffloadModel = true
}

// wanForceSDPA selects PyTorch SDPA over flash_attn kernels. Source-built flash_attn on
// SM120 (5080) can abort at runtime; SDPA is slower but stable on 16g consumer GPUs.
func wanForceSDPA(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_FORCE_SDPA")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" {
		return "1"
	}
	return "0"
}

// wanUnloadT5 releases T5-XXL from host RAM after prompt encode (~11G). Default on for 16g tier
// and for Animate-14B (24g DiT-on-GPU still needs host headroom for pose/ONNX).
func wanUnloadT5(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_UNLOAD_T5")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" || isWanAnimateProfile(cfg.Profile) {
		return "1"
	}
	return "0"
}

// wanVAECPU selects VAE device. Prefer GPU under mmgp (see wanVAECPUResolved / planWanHost).
func wanVAECPU(cfg model.VideoGenerationConfig) string {
	return wanVAECPUResolved(cfg, wanMMGP(cfg) == "1")
}

// wanMMGP enables mmgp layer/budget offload (WanGP). Default on for 16g TI2V — stock
// offload_model still does a full DiT model.to(cuda) (~10 GiB) and OOMs on 16 GB cards.
func wanMMGP(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" && isWanTI2VProfile(cfg.Profile) {
		return "1"
	}
	return "0"
}

// wanMMGPProfile selects mmgp profile 1–5. Default 5 (VerylowRAM_LowVRAM) for ~24 GiB host RAM.
func wanMMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP_PROFILE")); v != "" {
		return v
	}
	if wanMMGP(cfg) == "1" {
		return "5"
	}
	return ""
}

// wanMMGPQuantize turns on mmgp on-the-fly int8 transformer quant. Default off (bf16 quality).
func wanMMGPQuantize(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP_QUANTIZE")); v != "" {
		return v
	}
	return "0"
}

// clampWanFrames caps Wan 16g requests. Hunyuan, LTX, and H3 keep their own caps:
// a non-Wan profile with vram_tier 16g must not inherit Wan's 49-frame ceiling.
func clampWanFrames(cfg model.VideoGenerationConfig, frames, manifestFrames int) int {
	if frames <= 0 {
		return frames
	}
	if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(cfg.Profile)), "wan") {
		return frames
	}
	if cfg.VRAMTier != "16g" {
		return frames
	}
	max := wan16gDefaultMaxFrames(cfg.Profile)
	if manifestFrames > max {
		max = manifestFrames
	}
	if frames > max {
		return max
	}
	return frames
}

func wan16gDefaultMaxFrames(profile string) int {
	if profile == wanProfile22TI2V5B || isWanA14BCudaProfile(profile) {
		return wan22MaxFrames16g
	}
	return 49
}

// buildWanVideoPayload turns a manifest + request into run_script data.
// {job_id} in output paths is expanded in Python when the job starts—Go does not know the id yet.
// PythonBin/WAN_* point at the Wan venv because the embedded training interpreter lacks Wan deps.
func buildWanVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string, opts map[string]any) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}

	// A14B / Animate-2 MLX never go through video-cli --family wan or CUDA generate.py.
	if isWanA14BMLXProfile(vcfg.Profile) {
		return buildWanA14BMLXPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
	}
	if isWanAnimate2MLXProfile(vcfg.Profile) {
		return buildWanAnimate2MLXPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir, opts)
	}
	if isWanA14BCudaProfile(vcfg.Profile) {
		return buildWanA14BCudaPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	}

	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}

	scriptPath := filepath.Join(repo, "scripts", "video", "wan_video_generate.py")
	wanCLI := strings.TrimSpace(envconfig.Var("ZEROLLAMA_VIDEO_CLI"))
	if wanCLI == "" {
		wanCLI = strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_CLI"))
	}
	if wanCLI == "" {
		wanCLI = expandUserPath(modality.PathFor(cfg, "video_cli"))
	}
	if wanCLI == "" {
		wanCLI = expandUserPath(modality.PathFor(cfg, "wan_cli"))
	}
	useWanC := wanCLI != ""
	if useWanC {
		if st, err := os.Stat(wanCLI); err != nil || st.IsDir() {
			return wanVideoJobPayload{}, fmt.Errorf("ZEROLLAMA_VIDEO_CLI / ZEROLLAMA_WAN_CLI / backend_paths.video_cli|wan_cli not found: %s", wanCLI)
		}
		scriptPath = filepath.Join(repo, "scripts", "video", "wan_c_generate.py")
		if _, err := os.Stat(scriptPath); err != nil {
			return wanVideoJobPayload{}, fmt.Errorf("video-c wrapper script not found at %s", scriptPath)
		}
	} else if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("wan wrapper script not found at %s", scriptPath)
	}

	animate2 := isWanAnimate2Profile(vcfg.Profile)
	dancer := isWanDancerProfile(vcfg.Profile)
	var wanRepo, wanCkpt, wanVenv string
	switch {
	case dancer:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_dancer_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_dancer_ckpt"))
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_dancer_venv"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_dancer_repo and backend_paths.wan_dancer_ckpt are required")
		}
		if wanVenv == "" {
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv-dancer")
		}
	case animate2:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_animate2_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_animate2_ckpt"))
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_animate2_venv"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_animate2_repo and backend_paths.wan_animate2_ckpt are required")
		}
		if wanVenv == "" {
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv-animate2")
		}
	default:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_ckpt_dir"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_repo and backend_paths.wan_ckpt_dir are required")
		}
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_venv"))
		if wanVenv == "" {
			// install_wan_video.sh uses $WAN_ROOT/venv with repos under $WAN_ROOT/Wan2.1
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv")
		}
	}
	if st, err := os.Stat(wanCkpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan checkpoint dir missing at %s — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", wanCkpt, wanInstallProfile(vcfg.Profile))
	}
	if !wanCkptLooksPopulated(wanCkpt) {
		return wanVideoJobPayload{}, fmt.Errorf("Wan checkpoint dir at %s has no weight files (.pth/.safetensors) — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", wanCkpt, wanInstallProfile(vcfg.Profile))
	}
	pythonBin := filepath.Join(wanVenv, "bin", "python3")
	if !useWanC {
		if _, err := os.Stat(pythonBin); err != nil {
			return wanVideoJobPayload{}, fmt.Errorf("Wan venv python missing at %s — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", pythonBin, wanInstallProfile(vcfg.Profile))
		}
	} else {
		// wan_c_generate.sh is bash; training run_script still needs a python_bin field — use system python3.
		if p, err := exec.LookPath("python3"); err == nil {
			pythonBin = p
		} else {
			pythonBin = "/usr/bin/python3"
		}
	}

	outputPath := videoArtifactPath("{job_id}")

	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = defaultWanTimeout(vcfg.Profile)
	}

	hostPlan := planWanHost(vcfg)
	env := map[string]string{
		"WAN_PROFILE":            vcfg.Profile,
		"WAN_REPO":               wanRepo,
		"WAN_CKPT_DIR":           wanCkpt,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               vcfg.Size,
		"WAN_FRAMES":             strconv.Itoa(vcfg.Frames),
		"WAN_STEPS":              strconv.Itoa(vcfg.Steps),
		"WAN_OFFLOAD_MODEL":      strconv.FormatBool(vcfg.OffloadModel),
		"WAN_T5_CPU":             strconv.FormatBool(vcfg.T5CPU),
		"WAN_FORCE_SDPA":         wanForceSDPA(vcfg),
		"WAN_UNLOAD_T5":          wanUnloadT5(vcfg),
		"WAN_MMGP":               wanMMGP(vcfg),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_VENV":               wanVenv,
		"WAN_PYTHON":             pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		// Generic VIDEO_* aliases so future runners (RIFE) share the same contract.
		"VIDEO_OUTPUT_PATH": outputPath,
		"VIDEO_FRAMES":      strconv.Itoa(vcfg.Frames),
		"VIDEO_SIZE":        vcfg.Size,
	}
	applyWanHostPlanEnv(env, hostPlan)
	if useWanC {
		applyWanCJobEnv(env, cfg, wanCLI)
	}
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if profile := wanMMGPProfile(vcfg); profile != "" {
		env["WAN_MMGP_PROFILE"] = profile
	}
	if q := wanMMGPQuantize(vcfg); q != "" {
		env["WAN_MMGP_QUANTIZE"] = q
	}
	if gguf := expandUserPath(modality.PathFor(cfg, "wan_gguf_path")); gguf != "" {
		env["WAN_GGUF_PATH"] = gguf
	}
	if strings.HasPrefix(strings.ToLower(vcfg.Profile), "wan2.2") && !animate2 && !dancer {
		env["WAN_CONVERT_MODEL_DTYPE"] = "true"
	}
	switch {
	case dancer:
		applyWanDancerJobEnv(env, vcfg, opts, keyframeDir)
	case animate2:
		applyWanAnimate2JobEnv(env, vcfg, opts, keyframeDir)
	case isWanAnimateProfile(vcfg.Profile):
		applyWanAnimateJobEnv(env, opts, keyframeDir)
	case keyframeDir != "":
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["WAN_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["WAN_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
	}

	payload := wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   vcfg.Size,
	}
	return payload, nil
}

// applyWanDancerJobEnv sets env for Wan-Dancer-14B (music-to-dance; global then local torchrun).
// Materialize order is 000=reference image, 001=music. Prompt is the dance caption.
func applyWanDancerJobEnv(env map[string]string, vcfg model.VideoGenerationConfig, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_MMGP"] = "0"
	env["WAN_UNLOAD_T5"] = "0"
	env["WAN_FORCE_SDPA"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")
	delete(env, "WAN_ANIMATE_MODE")
	delete(env, "WAN_REFERT_NUM")
	delete(env, "WAN_DRIVING_VIDEO")
	delete(env, "VIDEO_DRIVING_VIDEO")

	// Global stage uses steps from the request/manifest (default 48); local is fixed at 24.
	steps := vcfg.Steps
	if steps <= 0 {
		steps = wanDancerGlobalSteps
	}
	env["WAN_STEPS"] = strconv.Itoa(steps)
	env["WAN_DANCER_GLOBAL_STEPS"] = strconv.Itoa(steps)
	env["WAN_DANCER_LOCAL_STEPS"] = strconv.Itoa(wanDancerLocalSteps)
	env["WAN_CFG_SCALE"] = strconv.Itoa(wanDancerCfgScale)
	env["WAN_FRAMES"] = "149"
	// API size is width×height; upstream CLI takes --width/--height (portrait 720×1280 → w=720 h=1280).
	w, h := parseWxH(vcfg.Size)
	if w <= 0 || h <= 0 {
		w, h = 720, 1280
	}
	env["WAN_WIDTH"] = strconv.Itoa(w)
	env["WAN_HEIGHT"] = strconv.Itoa(h)
	env["WAN_SIZE"] = fmt.Sprintf("%dx%d", w, h)

	maxSec := wanDancerDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanDancerDefaultMaxSec)
		}
	}
	if maxSec < wanDancerMinSeconds {
		maxSec = wanDancerMinSeconds
	}
	if maxSec > wanDancerMaxSecondsCap {
		maxSec = wanDancerMaxSecondsCap
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	style := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "dance_style")))
	if style != "" {
		env["WAN_DANCE_STYLE"] = style
	}

	// Seed defaults to 0 — upstream CLI marks --seed required.
	if _, ok := env["WAN_SEED"]; !ok {
		env["WAN_SEED"] = "0"
		env["VIDEO_SEED"] = "0"
	}

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
		env["WAN_IMAGE"] = refer
		env["VIDEO_IMAGE"] = refer
	}
	if music := stagedFileWithPrefix(stagingDir, "001"); music != "" {
		env["WAN_MUSIC"] = music
		env["VIDEO_MUSIC"] = music
	}
}

// applyWanAnimate2JobEnv sets env for Wan2.2-Animate-2-14B (demo CLI; no pose preprocess).
// Materialize order is 000=reference image, 001=driving video. Prompt is the appearance caption.
func applyWanAnimate2JobEnv(env map[string]string, vcfg model.VideoGenerationConfig, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_MMGP"] = "0"
	env["WAN_UNLOAD_T5"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")
	delete(env, "WAN_ANIMATE_MODE")
	delete(env, "WAN_REFERT_NUM")

	w, h := parseWxH(vcfg.Size)
	env["WAN_WIDTH"] = strconv.Itoa(w)
	env["WAN_HEIGHT"] = strconv.Itoa(h)
	env["WAN_CLIP_LEN"] = strconv.Itoa(vcfg.Frames)
	env["WAN_STEPS"] = strconv.Itoa(vcfg.Steps)

	fps := wanAnimate2DefaultFPS
	if opts != nil {
		if v, ok := opts["fps"]; ok {
			fps = intFromAny(v, wanAnimate2DefaultFPS)
		}
	}
	if fps <= 0 {
		fps = wanAnimate2DefaultFPS
	}
	env["WAN_FPS"] = strconv.Itoa(fps)

	guide := wanAnimate2DefaultGuide
	if opts != nil {
		if v, ok := opts["sample_guide_scale"]; ok {
			guide = floatFromAny(v, wanAnimate2DefaultGuide)
		} else if v, ok := opts["guide_scale"]; ok {
			guide = floatFromAny(v, wanAnimate2DefaultGuide)
		}
	}
	env["WAN_SAMPLE_GUIDE_SCALE"] = strconv.FormatFloat(guide, 'f', -1, 64)

	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		maxSec = wanAnimateDefaultMaxSec
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
	}
	if driving := stagedFileWithPrefix(stagingDir, "001"); driving != "" {
		env["WAN_DRIVING_VIDEO"] = driving
		env["VIDEO_DRIVING_VIDEO"] = driving
	}
}

// applyWanAnimateJobEnv sets env for Wan2.2-Animate-14B (character still + driving video).
// Materialize order is 000=reference image, 001=driving video.
func applyWanAnimateJobEnv(env map[string]string, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_UNLOAD_T5"] = "1"
	env["WAN_MMGP"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")

	mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode")))
	if mode == "" {
		mode = "animation"
	}
	env["WAN_ANIMATE_MODE"] = mode

	refert := 1
	if opts != nil {
		if v, ok := opts["refert_num"]; ok {
			refert = intFromAny(v, 1)
		}
	}
	env["WAN_REFERT_NUM"] = strconv.Itoa(refert)

	fps := wanAnimateDefaultFPS
	if opts != nil {
		if v, ok := opts["fps"]; ok {
			fps = intFromAny(v, wanAnimateDefaultFPS)
		}
	}
	if fps <= 0 {
		fps = wanAnimateDefaultFPS
	}
	env["WAN_FPS"] = strconv.Itoa(fps)

	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		maxSec = wanAnimateDefaultMaxSec
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
	}
	if driving := stagedFileWithPrefix(stagingDir, "001"); driving != "" {
		env["WAN_DRIVING_VIDEO"] = driving
		env["VIDEO_DRIVING_VIDEO"] = driving
	}
}

// applyWanCJobEnv points the training run_script at video-cli --family wan.
// Darwin defaults to host UMA kernels so /v1/videos works without uma_daemon.
func applyWanCJobEnv(env map[string]string, cfg model.ConfigV2, wanCLI string) {
	env["WAN_CLI"] = wanCLI
	env["VIDEO_CLI"] = wanCLI
	env["VIDEO_FAMILY"] = "wan"
	if v := expandUserPath(modality.PathFor(cfg, "wan_c_vocab")); v != "" {
		env["WAN_C_VOCAB"] = v
	} else if v := strings.TrimSpace(envconfig.Var("WAN_C_VOCAB")); v != "" {
		env["WAN_C_VOCAB"] = expandUserPath(v)
	}
	if v := strings.TrimSpace(envconfig.Var("UMA_SOCK")); v != "" {
		env["UMA_SOCK"] = v
	}
	if v := strings.TrimSpace(envconfig.Var("UMA_WAN_LOCAL")); v != "" {
		env["UMA_WAN_LOCAL"] = v
		return
	}
	if runtime.GOOS == "darwin" && strings.TrimSpace(env["UMA_SOCK"]) == "" {
		env["UMA_WAN_LOCAL"] = "1"
	}
}

func defaultWanTimeout(profile string) int {
	switch {
	case isWanA14BMLXProfile(profile):
		return wanA14BMLXTimeoutSec
	case isWanAnimate2MLXProfile(profile):
		return wanAnimate2MLXTimeoutSec
	case isWanA14BCudaProfile(profile):
		return wanA14BTimeoutSec
	case isWanDancerProfile(profile):
		return wanDancerTimeoutSec
	case isWanAnimate2Profile(profile):
		return wanAnimate2TimeoutSec
	case isWanAnimateProfile(profile):
		return wanAnimateTimeoutSec
	case profile == wanProfile22TI2V5B:
		return 3600
	case profile == wanProfile21T2V13B:
		return 2700
	default:
		return 2700
	}
}

// wanInstallProfile maps video_generation.profile to install_wan_video.sh --profile.
func wanInstallProfile(profile string) string {
	switch {
	case isWanA14BMLXProfile(profile):
		return "a14b-mlx"
	case isWanAnimate2MLXProfile(profile):
		return "animate2-mlx"
	case isWanA14BCudaProfile(profile):
		return "a14b"
	case isWanDancerProfile(profile):
		return "dancer"
	case isWanAnimate2Profile(profile):
		return "animate2"
	case isWanAnimateProfile(profile):
		return "animate"
	case profile == wanProfile22TI2V5B:
		return "2.2"
	case profile == wanProfile21T2V13B:
		return "1.3b"
	default:
		return "all"
	}
}

// wanCkptLooksPopulated is true when the checkpoint dir has at least one weight file.
// Walks nested dirs: Animate-2 HF snapshots keep weights under wan_animate_2/ and videomodel/,
// not the snapshot root (README + dirs only).
func wanCkptLooksPopulated(dir string) bool {
	found := false
	_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || found {
			return err
		}
		if d.IsDir() {
			return nil
		}
		n := strings.ToLower(d.Name())
		if strings.HasSuffix(n, ".pth") || strings.HasSuffix(n, ".safetensors") || strings.HasSuffix(n, ".pt") {
			found = true
			return fs.SkipAll
		}
		return nil
	})
	return found
}
