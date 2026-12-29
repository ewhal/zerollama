// LTX (Wan2GP CUDA + Darwin ltx-mlx) and MiniMax-H3 (video-cli + Wan2GP CUDA)
// video generation profile helpers, checkpoint checks, and run_script payload builders.
package server

import (
	"errors"
	"fmt"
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
	ltxProfile2BDistill  = "ltxv-2b-distilled"
	ltxProfile2BMlx      = "ltxv-2b-mlx"
	ltxProfile13BMlx     = "ltxv-13b-mlx"
	ltxProfile25Distill  = "ltx2.5-22b-distilled" // Wan2GP ltx2_25_22B_distilled + control
	h3ProfileTinyT2VA    = "h3-tiny-t2va"
	h3Profile768T2VA     = "h3-768-t2va"
	h3ProfileFL2VAFull   = "h3-fl2va-full"
	h3ProfileFL2VAPruned = "h3-fl2va-pruned"
	h3RunnerWan2GP       = "h3-wan2gp"
	ltx16gDefaultFrames  = 17
	ltx2bDefaultSize     = "512x512"
	ltx2bDefaultSteps    = 8
	ltx25DefaultSize     = "1280x704"
	ltx25DefaultSteps    = 8
	ltx25DefaultFrames   = 97 // ~4s @ 24fps; Wan2GP sample uses 241 — admit longer via manifest
	ltx25TimeoutSec      = 7200
	// Measured astra OOM (2026-10-02): serve RSS peaked ~54 GiB while mmgp restaged
	// 19 GiB DiT + 13 GiB Gemma4; 48 GiB MemAvailable was not enough headroom with
	// desktop/irodori/swap pressure. Require 72 GiB free or refuse before thrash.
	ltx25MinHostGiB          = 72
	ltxMlxDefaultSize        = "768x480"
	ltxMlxDefaultSteps       = 4
	ltxMlx13BDefaultSize     = "1280x720" // ltx-mlx --resolution 720p is height 720, width 1280
	ltxMlx13BDefaultSteps    = 8
	ltxMlx13BDefaultFrames   = 41
	ltxMlx13BTimeoutSec      = 1800
	ltxMlxTimeoutSec         = 600
	ltx2bMinHostGiB          = 8 // 2B fp8 + T5; see docs/design/media/ltx-t2v.md
	h3TinyFrames             = 5
	h3TinyDefaultSteps       = 2
	h3768DefaultSteps        = 8
	h3DefaultDitLayers       = 50
	h3MaxDitLayers           = 50
	h3TinySize               = "32x32"
	h3768Size                = "768x768"
	ltxDefaultTimeoutSec     = 2700
	h3DefaultTimeoutSec      = 900
	h3768TimeoutSec          = 14400
	h3Wan2GPTimeoutSec       = 7200 // full FL2VA 33B + mmgp on consumer GPU
	h3Wan2GPDefaultFrames    = 17
	h3Wan2GPDefaultSteps     = 8
	h3Wan2GPDefaultSize      = "480x832" // Wan2GP H3 common portrait-ish
	h3Wan2GPMinHostGiB       = 32        // DiT+TE staging; astra has ~125 GiB
	h3Wan2GPPrunedMinHostGiB = 24
	ltxDefaultMinHostGiB     = 12 // Wan mmgp+GPU-VAE class; see docs/design/media/ltx-t2v.md
)

// errLtxLastFrame matches mlx-serve #260: do not silently drop last-frame pins.
var errLtxLastFrame = errors.New("ltx-mlx cannot honor last_frame_image: community CLI is first-frame --image only (no last-frame VAE). Use one still via keyframes[0] or first_frame_image")

func validateLtxMLXLastFrame(opts map[string]any, labels []string) error {
	if media.OptionString(opts, "last_frame_image") != "" {
		return errLtxLastFrame
	}
	if len(labels) > 1 {
		return errLtxLastFrame
	}
	return nil
}

func isLtxProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == ltxProfile13BDistill || p == ltxProfile2BDistill || strings.HasPrefix(p, "ltxv") || strings.HasPrefix(p, "ltx")
}

func isLtxMLXProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if p == ltxProfile2BMlx || p == ltxProfile13BMlx {
		return true
	}
	// "mlx" alone also matches Wan A14B and Hunyuan MLX tags.
	return strings.HasPrefix(p, "ltx") && strings.Contains(p, "mlx")
}

func isLtxMLX13BProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if !isLtxMLXProfile(p) {
		return false
	}
	return p == ltxProfile13BMlx || strings.Contains(p, "-13b") || strings.Contains(p, "_13b")
}

func isLtxMLXJob(vcfg model.VideoGenerationConfig) bool {
	if strings.EqualFold(strings.TrimSpace(vcfg.Runner), "ltx-mlx") {
		return true
	}
	return isLtxMLXProfile(vcfg.Profile)
}

// errLtxMLXUnsupportedPlatform is nil on Darwin; elsewhere Apple MLX / ltx-mlx cannot run.
func errLtxMLXUnsupportedPlatform() error {
	if runtime.GOOS == "darwin" {
		return nil
	}
	return fmt.Errorf(
		"ltx-mlx runner is not supported on this platform (%s/%s); Apple MLX requires macOS — use Wan2GP/CUDA tags ltxv-2b-distilled:lab or ltxv-13b-distilled:16g (do not run install_ltx_mlx.sh here)",
		runtime.GOOS, runtime.GOARCH,
	)
}

func isLtx25Profile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isLtxMLXProfile(p) {
		return false
	}
	return p == ltxProfile25Distill ||
		strings.HasPrefix(p, "ltx2.5") ||
		strings.HasPrefix(p, "ltx2_25")
}

func isLtx2BProfile(profile string) bool {
	if isLtxMLXProfile(profile) || isLtx25Profile(profile) {
		return false
	}
	p := strings.ToLower(strings.TrimSpace(profile))
	// LTXV 2B only — must not match ltx2* (LTX-2.x) via bare "2b" substring.
	return p == ltxProfile2BDistill || strings.HasPrefix(p, "ltxv-2b") || strings.Contains(p, "ltxv_2b") || strings.Contains(p, "ltxv-2b")
}

// clampLtxFrames: LTXV wants frames = 17 + 8*k (handler frames_minimum/steps). Cap 16g.
// LTX-2.5 uses the same 8k+1 cadence; allow longer clips on non-16g (astra 2×4090).
func clampLtxFrames(cfg model.VideoGenerationConfig, frames, manifestFrames int) int {
	if frames <= 0 {
		return frames
	}
	max := 41 // ~1.3s @ 30fps class for 16g first slice
	if isLtx25Profile(cfg.Profile) {
		max = 97
		if cfg.VRAMTier != "16g" {
			max = 241 // Wan2GP LTX-2.5 sample length
		}
	} else if cfg.VRAMTier != "16g" {
		max = 97
	}
	if manifestFrames > max {
		max = manifestFrames
	}
	if frames > max {
		frames = max
	}
	// Snap down to LTXV / LTX-2 legal length: 17 + 8*k (also 1 + 8*k family)
	if frames < 17 {
		return 17
	}
	return 17 + ((frames-17)/8)*8
}

// buildLtxVideoPayload turns a manifest + request into run_script data for Wan2GP LTXV.
func buildLtxVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}

	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}

	if isLtxMLXJob(vcfg) {
		return buildLtxMlxVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	}

	scriptPath := filepath.Join(repoRoot, "scripts", "video", "ltx_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx wrapper script not found at %s", scriptPath)
	}

	wan2gpRepo := expandUserPath(modality.PathFor(cfg, "wan2gp_repo"))
	wan2gpCkpt := expandUserPath(modality.PathFor(cfg, "wan2gp_ckpt_dir"))
	if wan2gpRepo == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.wan2gp_repo is required")
	}
	if wan2gpCkpt == "" {
		wan2gpCkpt = filepath.Join(wan2gpRepo, "ckpts")
	}
	if st, err := os.Stat(wan2gpRepo); err != nil || !st.IsDir() {
		hint := "./scripts/video/install_ltx_wan2gp.sh"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP repo missing at %s — clone sibling or run %s", wan2gpRepo, hint)
	}
	if st, err := os.Stat(wan2gpCkpt); err != nil || !st.IsDir() {
		hint := "./scripts/video/install_ltx_wan2gp.sh --weights-only"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --weights-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP checkpoint dir missing at %s — run %s", wan2gpCkpt, hint)
	}
	if !ltxCkptLooksPopulated(wan2gpCkpt, vcfg.Profile) {
		hint := "./scripts/video/install_ltx_wan2gp.sh --weights-only"
		family := "LTXV"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --weights-only"
			family = "LTX-2.5"
		} else if isLtx2BProfile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx_wan2gp.sh --2b-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("%s weights missing under %s — run %s", family, wan2gpCkpt, hint)
	}

	wan2gpVenv := expandUserPath(modality.PathFor(cfg, "wan2gp_venv"))
	if wan2gpVenv == "" {
		wan2gpVenv = filepath.Join(filepath.Dir(wan2gpCkpt), "venv")
		if filepath.Base(wan2gpCkpt) != "ckpts" {
			wan2gpVenv = filepath.Join(expandUserPath("~/.zerollama/third_party/wan2gp"), "venv")
		}
	}
	pythonBin := filepath.Join(wan2gpVenv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		hint := "./scripts/video/install_ltx_wan2gp.sh --venv-only"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --venv-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP venv python missing at %s — run %s", pythonBin, hint)
	}

	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		switch {
		case isLtx25Profile(vcfg.Profile):
			timeout = ltx25TimeoutSec
		case isLtx2BProfile(vcfg.Profile):
			timeout = 900
		default:
			timeout = ltxDefaultTimeoutSec
		}
	}

	modelType := ltxWan2GPModelType(vcfg.Profile)
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MODEL_TYPE")); v != "" {
		modelType = v
	}

	env := map[string]string{
		"LTX_PROFILE":            vcfg.Profile,
		"LTX_MODEL_TYPE":         modelType,
		"LTX_PROMPT":             prompt,
		"LTX_SIZE":               vcfg.Size,
		"VIDEO_SIZE":             vcfg.Size,
		"VIDEO_MODEL":            modelName,
		"LTX_FRAMES":             strconv.Itoa(vcfg.Frames),
		"LTX_STEPS":              strconv.Itoa(vcfg.Steps),
		"LTX_OUTPUT_PATH":        outputPath,
		"LTX_MMGP_PROFILE":       ltxMMGPProfile(vcfg),
		"LTX_ATTENTION":          "sdpa",
		"WAN2GP_REPO":            wan2gpRepo,
		"WAN2GP_CKPT_DIR":        wan2gpCkpt,
		"WAN2GP_VENV":            wan2gpVenv,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(vcfg.Frames),
	}
	if isLtx25Profile(vcfg.Profile) {
		env["LTX_FPS"] = "24"
		env["LTX_VRAM_NEED_MIB"] = "18000"
	} else if isLtx2BProfile(vcfg.Profile) {
		env["LTX_VRAM_NEED_MIB"] = "8000"
	} else {
		env["LTX_VRAM_NEED_MIB"] = "14000"
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_DRY_RUN")); dry != "" {
		env["LTX_DRY_RUN"] = dry
	}
	if seed != nil {
		env["LTX_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	// LTX-2.5 control: stage keyframes → image_start / image_end via VIDEO_KEYFRAME_DIR.
	if keyframeDir != "" && isLtx25Profile(vcfg.Profile) {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["LTX_IMAGE_START"] = first
			env["LTX_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
		if last := lastStillInDir(keyframeDir); last != "" && last != env["LTX_IMAGE_START"] {
			env["LTX_IMAGE_END"] = last
		}
	}

	return wanVideoJobPayload{
		ScriptPath: scriptPath,
		PythonBin:  pythonBin,
		// WHY Wan2GP repo cwd: shared.api creates loras/<family> relative to process root;
		// /opt/zerollama is wrong and a root-owned wan2gp/loras tree fails at loading_model (~27%).
		WorkingDir:  wan2gpRepo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   vcfg.Size,
	}, nil
}

func buildLtxMlxVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if err := errLtxMLXUnsupportedPlatform(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "ltx_mlx_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx wrapper not found at %s", scriptPath)
	}
	modelDir := expandUserPath(modality.PathFor(cfg, "ltx_mlx_model_dir"))
	if modelDir == "" {
		modelDir = expandUserPath("~/.zerollama/third_party/ltx-mlx/models/LTX")
	}
	if st, err := os.Stat(modelDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx model dir missing at %s — run ./scripts/video/install_ltx_mlx.sh", modelDir)
	}
	need13B := isLtxMLX13BProfile(vcfg.Profile)
	if !ltxMlxModelDirLooksPopulated(modelDir) {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx weights missing under %s — run ./scripts/video/install_ltx_mlx.sh", modelDir)
	}
	if need13B && !ltxMlx13BLooksPopulated(modelDir) {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx 13B weights missing under %s — run ./scripts/video/install_ltx_mlx.sh --13b-only", modelDir)
	}
	pythonBin := resolveLtxMlxPython(cfg, repoRoot)
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx python missing at %s — run ./scripts/video/install_ltx_mlx.sh --venv-only", pythonBin)
	}
	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		if need13B {
			timeout = ltxMlx13BTimeoutSec
		} else {
			timeout = ltxMlxTimeoutSec
		}
	}
	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		if need13B {
			size = ltxMlx13BDefaultSize
		} else {
			size = ltxMlxDefaultSize
		}
	}
	frames := vcfg.Frames
	if frames <= 0 {
		if need13B {
			frames = ltxMlx13BDefaultFrames
		} else {
			frames = ltx16gDefaultFrames
		}
	}
	steps := vcfg.Steps
	if steps <= 0 {
		if need13B {
			steps = ltxMlx13BDefaultSteps
		} else {
			steps = ltxMlxDefaultSteps
		}
	}
	ditModel := "2b"
	if need13B {
		ditModel = "13b"
	}
	env := map[string]string{
		"LTX_PROFILE":            vcfg.Profile,
		"LTX_PROMPT":             prompt,
		"LTX_SIZE":               size,
		"LTX_FRAMES":             strconv.Itoa(frames),
		"LTX_STEPS":              strconv.Itoa(steps),
		"LTX_MODEL":              ditModel,
		"LTX_OUTPUT_PATH":        outputPath,
		"LTX_MLX_MODEL_DIR":      modelDir,
		"LTX_MLX_PYTHON":         pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_DRY_RUN")); dry != "" {
		env["LTX_DRY_RUN"] = dry
	}
	if seed != nil {
		env["LTX_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if keyframeDir != "" {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["LTX_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
	}
	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func resolveLtxMlxPython(cfg model.ConfigV2, repoRoot string) string {
	if p := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MLX_PYTHON")); p != "" {
		return p
	}
	if p := expandUserPath(modality.PathFor(cfg, "ltx_mlx_venv")); p != "" {
		for _, name := range []string{"python3", "python"} {
			cand := filepath.Join(p, "bin", name)
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				return cand
			}
		}
	}
	home := expandUserPath("~/.zerollama/third_party/ltx-mlx/venv/bin/python3")
	if st, err := os.Stat(home); err == nil && !st.IsDir() {
		return home
	}
	sibling := filepath.Join(filepath.Dir(repoRoot), "ltx-mlx", ".venv", "bin", "python3")
	if st, err := os.Stat(sibling); err == nil && !st.IsDir() {
		return sibling
	}
	if p, err := exec.LookPath("python3"); err == nil {
		return p
	}
	return "/usr/bin/python3"
}

func ltxMlxModelDirLooksPopulated(dir string) bool {
	if st, err := os.Stat(filepath.Join(dir, "tokenizer", "spiece.model")); err != nil || st.IsDir() {
		return false
	}
	if st, err := os.Stat(filepath.Join(dir, "text_encoder", "config.json")); err != nil || st.IsDir() {
		return false
	}
	matches, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(matches) == 0 {
		matches, err = filepath.Glob(filepath.Join(dir, "ltxv-2b-0.9.8-distilled*.safetensors"))
	}
	return err == nil && len(matches) > 0
}

func ltxMlx13BLooksPopulated(dir string) bool {
	cands := []string{
		filepath.Join(dir, "LTX 13B", "ltxv-13b-0.9.8-distilled.safetensors"),
		filepath.Join(dir, "ltxv-13b-0.9.8-distilled.safetensors"),
	}
	for _, p := range cands {
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Size() > 0 {
			return true
		}
	}
	matches, err := filepath.Glob(filepath.Join(dir, "**", "ltxv-13b-0.9.8-distilled*.safetensors"))
	return err == nil && len(matches) > 0
}

func ltxWan2GPModelType(profile string) string {
	if isLtx25Profile(profile) {
		return "ltx2_25_22B_distilled"
	}
	if isLtx2BProfile(profile) {
		return "ltxv_2b_distilled"
	}
	return "ltxv_distilled"
}

func ltxMMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MMGP_PROFILE")); v != "" {
		return v
	}
	if isLtx25Profile(cfg.Profile) {
		// 22B + Gemma4: prefer heavier offload even on dual-GPU hosts.
		return "5"
	}
	if cfg.VRAMTier == "16g" {
		return "5"
	}
	if isLtx2BProfile(cfg.Profile) {
		return "4"
	}
	return "4"
}

func ltxCkptLooksPopulated(dir, profile string) bool {
	need := []string{
		"ltxv_0.9.8_13B_distilled_quanto_bf16_int8.safetensors",
		"ltxv_0.9.7_VAE.safetensors",
	}
	if isLtx25Profile(profile) {
		need = []string{
			"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
			"ltx-2.5-22b_video_vae_bf16.safetensors",
			"ltx-2.5-22b_audio_vae_bf16.safetensors",
			"gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
			"gemma4-12b-ltx-v1/tokenizer.json",
		}
		// Accept bf16 / nvfp4 DiT as alternate to int8.
		ditOK := false
		for _, n := range []string{
			"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
			"ltx-2.5-22b-distilled_diffusion_model_bf16.safetensors",
			"ltx-2.5-22b-distilled_diffusion_model_nvfp4.safetensors",
		} {
			if st, err := os.Stat(filepath.Join(dir, n)); err == nil && !st.IsDir() && st.Size() >= 1024 {
				ditOK = true
				break
			}
		}
		if !ditOK {
			return false
		}
		need = []string{
			"ltx-2.5-22b_video_vae_bf16.safetensors",
			"ltx-2.5-22b_audio_vae_bf16.safetensors",
			"gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
			"gemma4-12b-ltx-v1/tokenizer.json",
		}
	} else if isLtx2BProfile(profile) {
		need = []string{
			"ltxv-2b-0.9.8-distilled-fp8.safetensors",
			"ltxv_0.9.7_VAE.safetensors",
		}
	}
	for _, n := range need {
		if st, err := os.Stat(filepath.Join(dir, n)); err != nil || st.IsDir() || st.Size() < 1024 {
			return false
		}
	}
	return true
}

func isH3Profile(profile string) bool {
	return isH3VideoCliProfile(profile) || isH3Wan2GPProfile(profile)
}

func isH3VideoCliProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileTinyT2VA || p == h3Profile768T2VA
}

func isH3Wan2GPProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileFL2VAFull || p == h3ProfileFL2VAPruned || strings.HasPrefix(p, "h3-fl2va")
}

func isH3Wan2GPJob(vcfg model.VideoGenerationConfig) bool {
	if strings.EqualFold(strings.TrimSpace(vcfg.Runner), h3RunnerWan2GP) {
		return true
	}
	return isH3Wan2GPProfile(vcfg.Profile)
}

func isH3Canvas768(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3Profile768T2VA || (strings.HasPrefix(p, "h3-") && strings.Contains(p, "768") && !isH3Wan2GPProfile(p))
}

func buildH3VideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "wan_c_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("video-c wrapper script not found at %s", scriptPath)
	}
	cli := strings.TrimSpace(envconfig.Var("ZEROLLAMA_VIDEO_CLI"))
	if cli == "" {
		cli = strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_CLI"))
	}
	if cli == "" {
		cli = expandUserPath(modality.PathFor(cfg, "video_cli"))
	}
	if cli == "" {
		cli = expandUserPath(modality.PathFor(cfg, "wan_cli"))
	}
	cli = resolveRepoPath(repoRoot, cli)
	if cli == "" {
		return wanVideoJobPayload{}, errors.New("ZEROLLAMA_VIDEO_CLI / backend_paths.video_cli is required for h3")
	}
	if st, err := os.Stat(cli); err != nil || st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("video-cli not found: %s", cli)
	}
	ckpt := expandUserPath(modality.PathFor(cfg, "h3_ckpt_dir"))
	if ckpt == "" {
		ckpt = expandUserPath(modality.PathFor(cfg, "wan_ckpt_dir"))
	}
	if ckpt == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.h3_ckpt_dir is required")
	}
	if st, err := os.Stat(ckpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("H3 checkpoint dir missing at %s", ckpt)
	}
	if !h3CkptLooksPopulated(ckpt) {
		return wanVideoJobPayload{}, fmt.Errorf("H3 VAE missing under %s (need FL2VA/video_vae)", ckpt)
	}
	pythonBin := "/usr/bin/python3"
	if p, err := exec.LookPath("python3"); err == nil {
		pythonBin = p
	}
	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		if isH3Canvas768(vcfg.Profile) {
			timeout = h3768TimeoutSec
		} else {
			timeout = h3DefaultTimeoutSec
		}
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = h3TinyDefaultSteps
	}
	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		if isH3Canvas768(vcfg.Profile) {
			size = h3768Size
		} else {
			size = h3TinySize
		}
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = h3TinyFrames
	}
	layers := strings.TrimSpace(envconfig.Var("H3_DIT_LAYERS"))
	if layers == "" && vcfg.DitLayers > 0 {
		layers = strconv.Itoa(vcfg.DitLayers)
	}
	if layers == "" {
		layers = strconv.Itoa(h3DefaultDitLayers)
	}
	env := map[string]string{
		"VIDEO_FAMILY":           "h3",
		"VIDEO_CLI":              cli,
		"WAN_CLI":                cli,
		"WAN_CKPT_DIR":           ckpt,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               size,
		"WAN_FRAMES":             strconv.Itoa(frames),
		"WAN_STEPS":              strconv.Itoa(steps),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
		"VIDEO_H3_LAYERS":        layers,
		"H3_DIT_LAYERS":          layers,
	}
	if steps >= h3768DefaultSteps {
		env["H3_SAMPLER"] = "res_multistep"
	}
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func h3CkptLooksPopulated(dir string) bool {
	candidates := []string{
		filepath.Join(dir, "FL2VA", "video_vae", "source"),
		filepath.Join(dir, "FL2VA", "video_vae"),
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && st.IsDir() {
			return true
		}
	}
	return false
}

// buildH3Wan2gpPayload queues MiniMax-H3 CUDA generate through Wan2GP (same control plane as LTX).
func buildH3Wan2gpPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "h3_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("h3 wan2gp wrapper script not found at %s", scriptPath)
	}

	wan2gpRepo := expandUserPath(modality.PathFor(cfg, "wan2gp_repo"))
	wan2gpCkpt := expandUserPath(modality.PathFor(cfg, "wan2gp_ckpt_dir"))
	if wan2gpRepo == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.wan2gp_repo is required for h3-wan2gp")
	}
	if wan2gpCkpt == "" {
		wan2gpCkpt = filepath.Join(wan2gpRepo, "ckpts")
	}
	if st, err := os.Stat(wan2gpRepo); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP repo missing at %s — clone sibling or run ./scripts/video/install_h3_wan2gp.sh", wan2gpRepo)
	}
	if st, err := os.Stat(wan2gpCkpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP checkpoint dir missing at %s — run ./scripts/video/install_h3_wan2gp.sh --weights-only", wan2gpCkpt)
	}
	if !h3Wan2gpCkptLooksPopulated(wan2gpCkpt, vcfg.Profile) {
		hint := "./scripts/video/install_h3_wan2gp.sh --weights-only"
		if isH3Wan2GPPrunedProfile(vcfg.Profile) {
			hint = "./scripts/video/install_h3_wan2gp.sh --pruned-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("MiniMax-H3 weights missing under %s — run %s", wan2gpCkpt, hint)
	}

	wan2gpVenv := expandUserPath(modality.PathFor(cfg, "wan2gp_venv"))
	if wan2gpVenv == "" {
		wan2gpVenv = filepath.Join(filepath.Dir(wan2gpCkpt), "venv")
		if filepath.Base(wan2gpCkpt) != "ckpts" {
			wan2gpVenv = filepath.Join(expandUserPath("~/.zerollama/third_party/wan2gp"), "venv")
		}
	}
	pythonBin := filepath.Join(wan2gpVenv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP venv python missing at %s — run ./scripts/video/install_h3_wan2gp.sh --venv-only", pythonBin)
	}

	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = h3Wan2GPTimeoutSec
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = h3Wan2GPDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = h3Wan2GPDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = h3Wan2GPDefaultSteps
	}

	modelType := h3Wan2GPModelType(vcfg.Profile)
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MODEL_TYPE")); v != "" {
		modelType = v
	}

	env := map[string]string{
		"H3_PROFILE":             vcfg.Profile,
		"H3_MODEL_TYPE":          modelType,
		"H3_PROMPT":              prompt,
		"H3_SIZE":                size,
		"H3_FRAMES":              strconv.Itoa(frames),
		"H3_STEPS":               strconv.Itoa(steps),
		"H3_OUTPUT_PATH":         outputPath,
		"H3_MMGP_PROFILE":        h3MMGPProfile(vcfg),
		"H3_ATTENTION":           "sdpa",
		"WAN2GP_REPO":            wan2gpRepo,
		"WAN2GP_CKPT_DIR":        wan2gpCkpt,
		"WAN2GP_VENV":            wan2gpVenv,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_DRY_RUN")); dry != "" {
		env["H3_DRY_RUN"] = dry
	}
	if seed != nil {
		env["H3_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}

	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func isH3Wan2GPPrunedProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileFL2VAPruned || (strings.HasPrefix(p, "h3-fl2va") && strings.Contains(p, "pruned"))
}

func h3Wan2GPModelType(profile string) string {
	if isH3Wan2GPPrunedProfile(profile) {
		return "minimax_h3_fl2va_pruned"
	}
	return "minimax_h3_fl2va"
}

func h3MMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MMGP_PROFILE")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" {
		return "5"
	}
	return "5"
}

func h3Wan2gpCkptLooksPopulated(dir, profile string) bool {
	dit := "MiniMax-H3-FL2VA_int8_convrot.safetensors"
	if isH3Wan2GPPrunedProfile(profile) {
		dit = "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
	}
	need := []string{
		dit,
		"minimax_h3_video_vae_fp8mix.safetensors",
		"MiniMax-H3-audio_vae_fp32.safetensors",
	}
	for _, n := range need {
		if st, err := os.Stat(filepath.Join(dir, n)); err != nil || st.IsDir() || st.Size() < 1024 {
			return false
		}
	}
	teDir := filepath.Join(dir, "Qwen3-VL-32B-Instruct")
	teCands := []string{
		filepath.Join(teDir, "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"),
		filepath.Join(teDir, "qwen3vl-32B-MiniMax-H3-Q2_K.gguf"),
		filepath.Join(teDir, "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
	}
	for _, p := range teCands {
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Size() > 1024 {
			return true
		}
	}
	return false
}
