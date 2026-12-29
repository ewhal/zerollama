// Wan text-to-video HTTP handlers (OpenAI /v1/videos).
//
// Why not the Python runtime or ggml runner: Wan needs a long PyTorch subprocess and
// multi-GB checkpoints outside Ollama blobs. We queue run_script on the embedded training
// worker so VRAM handoff, defer-when-busy, and PROGRESS logging match training T6.
// Go owns registry validation, payload/env assembly, artifact paths, and OpenAI status mapping.
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

type wanVideoJobPayload struct {
	ScriptPath  string            `json:"script_path"`
	PythonBin   string            `json:"python_bin,omitempty"`
	WorkingDir  string            `json:"working_dir,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	Timeout     int               `json:"timeout"`
	OutputPath  string            `json:"output_path"`
	SubmittedAt string            `json:"submitted_at,omitempty"`
	VideoModel  string            `json:"video_model,omitempty"`
	VideoSize   string            `json:"video_size,omitempty"`
}

// VideoCreateHandler accepts POST /v1/videos and queues a Wan run_script job.
// QueueOnBusy is always true so inference-first hosts get defer-* ids instead of 409 storms.
// PrepareForTraining (inside submit) unloads ggml/runtime before Wan grabs the GPU.
// acquireVideoExclusiveGPU then holds fulfillment=exclusive + BLOCK_INFERENCE until the
// job is terminal — WHY: request-scoped chat fulfillment ends when POST returns, but Wan
// runs for tens of minutes and must not share a 16GB card with llama-server reloads.
func (s *Server) VideoCreateHandler(c *gin.Context) {
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}

	v, ok := c.Get(middleware.CtxKeyVideoCreateRequest)
	if !ok {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, "missing video request"))
		return
	}
	req := v.(openai.VideoCreateRequest)

	if served, err := applyModelAlias(c, req.Model); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	} else {
		req.Model = served
	}
	if routed, rerr := s.routeForSurface(c, req.Model, videoRouteSignals(req)); rerr != nil {
		writeRouterError(c, rerr.dec, rerr.err)
		return
	} else {
		req.Model = routed
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}
	if modelRef.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "cloud models are not supported for local video generation"))
		return
	}

	name, err := getExistingName(modelRef.Name)
	if err != nil {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, fmt.Sprintf("could not resolve model %q: %v", req.Model, err)))
		return
	}

	m, err := GetModel(name.String())
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) || os.IsNotExist(err) {
			c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model)))
			return
		}
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}

	if err := m.CheckCapabilities(model.CapabilityVideoGen); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, fmt.Sprintf("%q does not support video generation", req.Model)))
		return
	}

	backend := modality.BackendFor(m.Config, model.ModalityVideoGeneration)
	if err := videoBackendErr(backend); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	cfg, err := resolveVideoGenerationConfig(m, req)
	if err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	mediaSession, keyframeLabels, err := media.ParseKeyframeRefs(req.Options)
	if err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}
	if err := validateVideoPlan(backend, cfg, req.Options, keyframeLabels); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	var keyframeDir string
	if (isWanA14BI2VProfile(cfg.Profile) || isHunyuan15I2VProfile(cfg.Profile)) && media.OptionString(req.Options, "reference_image") != "" {
		a14bSession, referLabel, aerr := media.ParseA14BImageRef(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel}
		_, metas, missing, rerr := store.ResolveMany(a14bSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(a14bSession, missing))
			return
		}
		refKindMsg := "wan2.2-i2v-a14b reference_image must be an image"
		stagingPrefix := "a14b"
		if isHunyuan15I2VProfile(cfg.Profile) {
			refKindMsg = "hunyuanvideo-1.5-i2v reference_image must be an image"
			stagingPrefix = "hunyuan"
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(a14bSession, []string{referLabel}, refKindMsg))
			return
		}
		stagingID := fmt.Sprintf("%s-%d", stagingPrefix, time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		missing, err = store.Materialize(a14bSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(a14bSession, missing))
			return
		}
	} else if isWanDancerProfile(cfg.Profile) {
		dancerSession, referLabel, musicLabel, aerr := media.ParseDancerMediaRefs(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel, musicLabel}
		_, metas, missing, rerr := store.ResolveMany(dancerSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(dancerSession, missing))
			return
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(dancerSession, []string{referLabel}, "wan dancer reference_image must be an image"))
			return
		}
		if metas[1].Kind != media.KindAudio {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(dancerSession, []string{musicLabel}, "wan dancer music must be audio"))
			return
		}
		stagingID := fmt.Sprintf("dancer-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// Materialize order: 000 = reference image, 001 = music.
		missing, err = store.Materialize(dancerSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(dancerSession, missing))
			return
		}
	} else if isWanAnimateFamilyProfile(cfg.Profile) {
		animateSession, referLabel, drivingLabel, aerr := media.ParseAnimateMediaRefs(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel, drivingLabel}
		_, metas, missing, rerr := store.ResolveMany(animateSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(animateSession, missing))
			return
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(animateSession, []string{referLabel}, "wan animate reference_image must be an image"))
			return
		}
		if metas[1].Kind != media.KindVideo {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(animateSession, []string{drivingLabel}, "wan animate driving_video must be a video"))
			return
		}
		stagingID := fmt.Sprintf("anim-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// Materialize order: 000 = reference image, 001 = driving video.
		missing, err = store.Materialize(animateSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(animateSession, missing))
			return
		}
	} else if len(keyframeLabels) > 0 {
		store := getMediaStore()
		paths, metas, missing, err := store.ResolveMany(mediaSession, keyframeLabels)
		if err != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}
		if len(missing) > 0 {
			// WHY structured media_missing: agents re-PUT listed labels without scraping messages.
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(mediaSession, missing))
			return
		}
		_ = paths
		var bad []string
		for i, meta := range metas {
			if meta.Kind != media.KindImage {
				bad = append(bad, keyframeLabels[i])
			}
		}
		if len(bad) > 0 {
			// WHY reject video here: Wan TI2V keyframes are stills; kind=video is reserved for morph / animate driving.
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(mediaSession, bad, "wan keyframes must be images; upload video clips for animate driving_video"))
			return
		}
		stagingID := fmt.Sprintf("kf-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// WHY materialize: freeze CAS into staging so LRU eviction cannot race a long Wan job.
		missing, err = store.Materialize(mediaSession, keyframeLabels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(mediaSession, missing))
			return
		}
	}

	opts := req.Options
	if opts == nil {
		opts = map[string]any{}
	}
	videoHints := mlxScheduleHints{
		Route:    "video_generation",
		Modality: mlxModalityVideoGeneration,
		Stream:   false,
	}
	if err := s.waitRequestQoS(c.Request.Context(), nil, opts, videoHints); err != nil {
		if keyframeDir != "" {
			// WHY cleanup on QoS fail: materialize already wrote staging; do not orphan kf-* dirs.
			_ = os.RemoveAll(keyframeDir)
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			c.JSON(http.StatusRequestTimeout, openai.NewError(http.StatusRequestTimeout, err.Error()))
			return
		}
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
		return
	}

	seed := req.Seed
	if seed == nil && req.Options != nil {
		if v, ok := req.Options["seed"]; ok {
			s := int64FromAny(v)
			seed = &s
		}
	}

	// WHY before payload/submit: refuse plans that will thrash host RAM into killing serve.
	// Exclusive GPU only coordinates VRAM/chat — host admission is the missing half.
	if err := admitVideoHostRAM(backend, cfg); err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
		return
	}

	createdAt := time.Now().UTC()
	payload, err := buildVideoJobPayload(backend, m.Config, cfg, req.Model, req.Prompt, seed, createdAt, keyframeDir, req.Options)
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}

	queueOnBusy := true
	res, err := s.submitTrainingJob(c.Request.Context(), "run_script", raw, TrainingSubmitOptions{
		QueueOnBusy: &queueOnBusy,
	})
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		if TrainingSubmitMisconfigured(err) {
			c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
			return
		}
		if TrainingSubmitConflict(err) {
			c.JSON(http.StatusConflict, openai.NewError(http.StatusConflict, err.Error()))
			return
		}
		c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
		return
	}

	// WHY after successful submit: exclusive must cover the whole async Wan job, not the
	// brief POST. Deferred (defer-*) jobs acquire on promote — holding while waiting for
	// idle would deadlock inference-first drain.
	if !res.Queued && videoExclusiveRequested(opts) {
		s.acquireVideoExclusiveGPU(c.Request.Context(), res.JobID)
	}

	video := openai.VideoFromSubmit(res.JobID, req.Model, cfg.Size, res.Queued, createdAt.Unix())
	c.JSON(http.StatusAccepted, video)
}

// buildVideoJobPayload dispatches by video_generation backend.
func buildVideoJobPayload(backend string, cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string, opts map[string]any) (wanVideoJobPayload, error) {
	switch backend {
	case model.BackendWan:
		return buildWanVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir, opts)
	case model.BackendLTX:
		return buildLtxVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	case model.BackendH3:
		if isH3Wan2GPJob(vcfg) {
			return buildH3Wan2gpPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
		}
		return buildH3VideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
	case model.BackendHunyuan:
		return buildHunyuanVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	case model.BackendRIFE:
		return wanVideoJobPayload{}, errors.New("rife backend is not implemented yet")
	default:
		return wanVideoJobPayload{}, fmt.Errorf("unsupported video_generation backend %q", backend)
	}
}

// VideoGetHandler returns GET /v1/videos/:id job status.
func (s *Server) VideoGetHandler(c *gin.Context) {
	id := c.Param("id")

	if s.training != nil {
		raw, err := s.videoJobStatusJSON(c.Request.Context(), id)
		if err == nil {
			var wrap struct {
				Job json.RawMessage `json:"job"`
			}
			if err := json.Unmarshal(raw, &wrap); err != nil || len(wrap.Job) == 0 {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, "invalid job status"))
				return
			}

			video, err := openai.VideoFromTrainingJob(wrap.Job)
			if err != nil {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
				return
			}
			// Keep defer-* ids stable in responses when the client polled the deferred job id.
			if isDeferredTrainingJobID(id) {
				video.ID = id
			}
			if video.Status == "completed" {
				if path, _, err := completedVideoOutputFromJob(wrap.Job); err == nil {
					persistCompletedVideoArtifact(video, path)
				}
			}
			c.JSON(http.StatusOK, video)
			return
		}
		if !errors.Is(err, trainingworker.ErrJobNotFound) {
			c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
			return
		}
	}

	// Durable fallback: mp4 + sidecar under generated/ (survives queue eviction / OOM restart).
	if video, _, ok := videoFromDiskArtifact(id); ok {
		c.JSON(http.StatusOK, video)
		return
	}
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}
	c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, "video job not found"))
}

// VideoContentHandler streams GET /v1/videos/:id/content (video/mp4).
func (s *Server) VideoContentHandler(c *gin.Context) {
	id := c.Param("id")

	if s.training != nil {
		raw, err := s.videoJobStatusJSON(c.Request.Context(), id)
		if err == nil {
			var wrap struct {
				Job json.RawMessage `json:"job"`
			}
			if err := json.Unmarshal(raw, &wrap); err != nil || len(wrap.Job) == 0 {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, "invalid job status"))
				return
			}

			path, statusCode, err := completedVideoOutputFromJob(wrap.Job)
			if err != nil {
				c.JSON(statusCode, openai.NewError(statusCode, err.Error()))
				return
			}

			safe, err := safeVideoArtifactPath(path)
			if err != nil {
				c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
				return
			}
			if video, err := openai.VideoFromTrainingJob(wrap.Job); err == nil {
				persistCompletedVideoArtifact(video, safe)
			}

			c.Header("Content-Type", "video/mp4")
			c.Header("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.mp4"`, id))
			c.File(safe)
			return
		}
		if !errors.Is(err, trainingworker.ErrJobNotFound) {
			c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
			return
		}
	}

	if _, path, ok := videoFromDiskArtifact(id); ok {
		safe, err := safeVideoArtifactPath(path)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		c.Header("Content-Type", "video/mp4")
		c.Header("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.mp4"`, id))
		c.File(safe)
		return
	}
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}
	c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, "video job not found"))
}

// VideoDeleteHandler handles DELETE /v1/videos/:id — client ack after downloading content.
//
// Removes the durable mp4+json under generated/. Also best-effort cancels a still-pending
// training/defer job. Idempotent: already-gone artifacts return 204.
func (s *Server) VideoDeleteHandler(c *gin.Context) {
	id := strings.TrimSpace(c.Param("id"))
	if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, `/\`) {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "invalid video id"))
		return
	}

	// Best-effort: stop a queued/deferred job (running jobs cannot be cancelled mid-DiT).
	if s.training != nil {
		if isDeferredTrainingJobID(id) {
			_, _ = s.cancelDeferredTrainingJob(id)
		} else {
			_, _ = s.training.CancelTrainingJob(c.Request.Context(), id)
		}
	}
	s.releaseVideoExclusiveGPU(id)

	if err := deleteVideoArtifact(id); err != nil {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}
	c.Status(http.StatusNoContent)
}

func (s *Server) videoJobStatusJSON(ctx context.Context, id string) ([]byte, error) {
	if isDeferredTrainingJobID(id) {
		return s.deferredTrainingJobStatusJSON(ctx, id)
	}
	if s == nil || s.training == nil {
		return nil, errors.New("training client unavailable")
	}
	b, err := s.training.JobTrainingStatusJSON(ctx, id)
	if err != nil {
		return nil, err
	}
	return b, nil
}

func resolveVideoGenerationConfig(m *Model, req openai.VideoCreateRequest) (model.VideoGenerationConfig, error) {
	if m == nil || m.Config.VideoGeneration == nil {
		return model.VideoGenerationConfig{}, errors.New("model manifest missing video_generation config")
	}
	cfg := *m.Config.VideoGeneration
	if cfg.Profile == "" {
		return model.VideoGenerationConfig{}, errors.New("video_generation.profile is required")
	}
	manifestFrames := cfg.Frames

	if req.Size != "" {
		cfg.Size = req.Size
	}
	if req.Options != nil {
		if v, ok := req.Options["frames"]; ok {
			cfg.Frames = intFromAny(v, cfg.Frames)
		}
		if v, ok := req.Options["steps"]; ok {
			cfg.Steps = intFromAny(v, cfg.Steps)
		}
		if v, ok := req.Options["layers"]; ok {
			cfg.DitLayers = intFromAny(v, cfg.DitLayers)
		}
	}
	cfg.Frames = clampWanFrames(cfg, cfg.Frames, manifestFrames)
	applyHunyuan15Defaults(&cfg)
	applyWanA14BDefaults(&cfg)
	applyWanAnimate2MLXDefaults(&cfg)
	if isLtxProfile(cfg.Profile) {
		cfg.Frames = clampLtxFrames(cfg, cfg.Frames, manifestFrames)
	}
	if isH3VideoCliProfile(cfg.Profile) {
		cfg.Frames = h3TinyFrames
		if isH3Canvas768(cfg.Profile) {
			cfg.Size = h3768Size
		} else {
			cfg.Size = h3TinySize
		}
		if cfg.DitLayers <= 0 {
			cfg.DitLayers = h3DefaultDitLayers
		}
		if cfg.DitLayers > h3MaxDitLayers {
			cfg.DitLayers = h3MaxDitLayers
		}
	}
	if cfg.Frames <= 0 {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Frames = ltxMlx13BDefaultFrames
		} else if isLtx25Profile(cfg.Profile) {
			cfg.Frames = ltx25DefaultFrames
		} else if isLtxProfile(cfg.Profile) {
			cfg.Frames = ltx16gDefaultFrames
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Frames = h3Wan2GPDefaultFrames
		} else if isH3VideoCliProfile(cfg.Profile) {
			cfg.Frames = h3TinyFrames
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Frames = 149
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Frames = 81
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Frames = 77
		} else {
			cfg.Frames = 49
		}
	}
	if cfg.Steps <= 0 {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Steps = ltxMlx13BDefaultSteps
		} else if isLtxMLXProfile(cfg.Profile) {
			cfg.Steps = ltxMlxDefaultSteps
		} else if isLtxProfile(cfg.Profile) {
			if isLtx25Profile(cfg.Profile) {
				cfg.Steps = ltx25DefaultSteps
			} else if isLtx2BProfile(cfg.Profile) {
				cfg.Steps = ltx2bDefaultSteps
			} else {
				cfg.Steps = 6
			}
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Steps = h3Wan2GPDefaultSteps
		} else if isH3VideoCliProfile(cfg.Profile) {
			if isH3Canvas768(cfg.Profile) {
				cfg.Steps = h3768DefaultSteps
			} else {
				cfg.Steps = h3TinyDefaultSteps
			}
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Steps = wanDancerGlobalSteps
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Steps = 40
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Steps = 20
		} else {
			cfg.Steps = 25
		}
	}
	if cfg.Size == "" {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Size = ltxMlx13BDefaultSize
		} else if isLtxMLXProfile(cfg.Profile) {
			cfg.Size = ltxMlxDefaultSize
		} else if isLtxProfile(cfg.Profile) {
			if isLtx25Profile(cfg.Profile) {
				cfg.Size = ltx25DefaultSize
			} else if isLtx2BProfile(cfg.Profile) {
				cfg.Size = ltx2bDefaultSize
			} else {
				cfg.Size = "768x512"
			}
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Size = h3Wan2GPDefaultSize
		} else if isH3VideoCliProfile(cfg.Profile) {
			if isH3Canvas768(cfg.Profile) {
				cfg.Size = h3768Size
			} else {
				cfg.Size = h3TinySize
			}
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Size = "720x1280"
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Size = "720x1280"
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Size = "1280x720"
		} else {
			cfg.Size = "832x480"
		}
	}
	applyWan16gVRAMDefaults(&cfg)
	return cfg, nil
}

func parseStrictWxH(size string) (w, h int, ok bool) {
	s := strings.ToLower(strings.TrimSpace(size))
	s = strings.ReplaceAll(s, "*", "x")
	parts := strings.Split(s, "x")
	if len(parts) != 2 {
		return 0, 0, false
	}
	wi, errW := strconv.Atoi(parts[0])
	hi, errH := strconv.Atoi(parts[1])
	if errW != nil || errH != nil || wi <= 0 || hi <= 0 {
		return 0, 0, false
	}
	return wi, hi, true
}

func parseWxH(size string) (int, int) {
	s := strings.ToLower(strings.TrimSpace(size))
	s = strings.ReplaceAll(s, "*", "x")
	parts := strings.Split(s, "x")
	if len(parts) != 2 {
		return 720, 1280
	}
	w, errW := strconv.Atoi(parts[0])
	h, errH := strconv.Atoi(parts[1])
	if errW != nil || errH != nil || w <= 0 || h <= 0 {
		return 720, 1280
	}
	return w, h
}

func stillNamesInDir(dir string) []string {
	if dir == "" {
		return nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	return names
}

func firstStillInDir(dir string) string {
	names := stillNamesInDir(dir)
	if len(names) == 0 {
		return ""
	}
	return filepath.Join(dir, names[0])
}

func lastStillInDir(dir string) string {
	names := stillNamesInDir(dir)
	if len(names) == 0 {
		return ""
	}
	return filepath.Join(dir, names[len(names)-1])
}

func stagedFileWithPrefix(dir, prefix string) string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasPrefix(name, prefix+".") || name == prefix {
			return filepath.Join(dir, name)
		}
	}
	return ""
}

func intFromAny(v any, def int) int {
	switch t := v.(type) {
	case float64:
		return int(t)
	case int:
		return t
	case int64:
		return int(t)
	case json.Number:
		n, _ := t.Int64()
		return int(n)
	case string:
		n, err := strconv.Atoi(t)
		if err != nil {
			return def
		}
		return n
	default:
		return def
	}
}

func floatFromAny(v any, def float64) float64 {
	switch t := v.(type) {
	case float64:
		return t
	case float32:
		return float64(t)
	case int:
		return float64(t)
	case int64:
		return float64(t)
	case json.Number:
		n, err := t.Float64()
		if err != nil {
			return def
		}
		return n
	case string:
		n, err := strconv.ParseFloat(t, 64)
		if err != nil {
			return def
		}
		return n
	default:
		return def
	}
}

func int64FromAny(v any) int64 {
	switch t := v.(type) {
	case float64:
		return int64(t)
	case int:
		return int64(t)
	case int64:
		return t
	case json.Number:
		n, _ := t.Int64()
		return n
	case string:
		n, _ := strconv.ParseInt(t, 10, 64)
		return n
	default:
		return 0
	}
}

// wanVideoJobMeta reads model/size metadata stored on run_script payloads (defer queue polling).
func wanVideoJobMeta(payload json.RawMessage) (modelName, size string) {
	var p struct {
		VideoModel string `json:"video_model"`
		VideoSize  string `json:"video_size"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		return "", ""
	}
	return p.VideoModel, p.VideoSize
}

func videoArtifactRoot() string {
	return filepath.Join(envconfig.Models(), "generated")
}

// videoArtifactPath is under $OLLAMA_MODELS/generated so operators can prune one directory.
func videoArtifactPath(jobID string) string {
	return filepath.Join(videoArtifactRoot(), jobID+".mp4")
}

func expandUserPath(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	if strings.HasPrefix(p, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return p
		}
		return filepath.Join(home, p[2:])
	}
	return p
}

// resolveRepoPath expands ~ and joins repo-relative paths (e.g. x/video-c/video-cli).
func resolveRepoPath(repoRoot, p string) string {
	p = expandUserPath(p)
	if p == "" || filepath.IsAbs(p) {
		return p
	}
	if repoRoot == "" {
		return p
	}
	return filepath.Join(repoRoot, p)
}

// safeVideoArtifactPath rejects paths outside generated/ so a malicious resultJson cannot
// serve arbitrary files via GET /v1/videos/:id/content.
func safeVideoArtifactPath(path string) (string, error) {
	root := videoArtifactRoot()
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(absRoot, 0o755); err != nil {
		return "", err
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(absRoot, absPath)
	if err != nil || strings.HasPrefix(rel, "..") {
		return "", errors.New("output path outside generated video directory")
	}
	if _, err := os.Stat(absPath); err != nil {
		return "", err
	}
	return absPath, nil
}

type trainingJobWire struct {
	Status     string `json:"status"`
	ResultJSON string `json:"resultJson"`
	Error      string `json:"error"`
}

// completedVideoOutputFromJob inspects a training job object and returns the output
// file path when the job has completed successfully. It also returns an HTTP status
// code for error responses:
//   - 202 when the job is still queued or running
//   - 410 when cancelled
//   - 502 when the result is malformed
//   - 500 when the job failed
func completedVideoOutputFromJob(jobJSON json.RawMessage) (path string, httpStatus int, err error) {
	var job trainingJobWire
	if err := json.Unmarshal(jobJSON, &job); err != nil {
		return "", http.StatusBadGateway, err
	}
	switch job.Status {
	case "completed":
		if job.ResultJSON != "" {
			var result map[string]any
			if err := json.Unmarshal([]byte(job.ResultJSON), &result); err == nil {
				if p, ok := result["output_path"].(string); ok && p != "" {
					return p, 0, nil
				}
			}
		}
		return "", http.StatusBadGateway, errors.New("job completed but no output_path in result")
	case "failed":
		msg := job.Error
		if msg == "" {
			msg = "video generation failed"
		}
		return "", http.StatusInternalServerError, errors.New(msg)
	case "pending", "running", "queued", "promoted":
		return "", http.StatusAccepted, errors.New("video is not ready yet; poll GET /v1/videos/:id until status is completed")
	case "cancelled":
		return "", http.StatusGone, errors.New("video job was cancelled")
	default:
		return "", http.StatusBadRequest, fmt.Errorf("video job status %q", job.Status)
	}
}
