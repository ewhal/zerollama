// ChatHandler serves POST /api/chat and chat-completion adapters (split from server/routes.go, R5).
package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/tools"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
)

func toolCallId() string {
	const letterBytes = "abcdefghijklmnopqrstuvwxyz0123456789"
	b := make([]byte, 8)
	for i := range b {
		b[i] = letterBytes[rand.Intn(len(letterBytes))]
	}
	return "call_" + strings.ToLower(string(b))
}

func preservedTokensForCompletion(builtinParser parsers.Parser) []string {
	if builtinParser != nil {
		return builtinParser.PreservedTokens()
	}
	return nil
}

func thinkingCloseForCompletion(builtinParser parsers.Parser, thinkTagParser *thinking.Parser) []string {
	if builtinParser != nil {
		return builtinParser.ThinkingClose()
	}
	if thinkTagParser != nil {
		return []string{thinkTagParser.ClosingTag}
	}
	return nil
}

func toolCallTagForCompletion(toolParser *tools.Parser) string {
	if toolParser == nil {
		return ""
	}
	return toolParser.Tag()
}

func (s *Server) ChatHandler(c *gin.Context) {
	checkpointStart := time.Now()

	body, err := io.ReadAll(c.Request.Body)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	// Trap 77: reject invented top-level keys on native /api/chat (parity with /v1).
	if err := api.CheckUnknownChatFields(body); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	c.Request.Body = io.NopCloser(bytes.NewReader(body))

	var req api.ChatRequest
	if err := c.ShouldBindJSON(&req); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if err := api.ApplyChatThinkingAliases(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if len(req.Tools) > 0 && formatHasGrammarConstraint(req.Format) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": errGrammarWithTools})
		return
	}

	EnsureAgentPromptCacheKey(&req)
	recordInferenceAccessCacheKey(c, modality.ExtractPromptCacheKey(req.Options))
	modality.WarnPrefixMMCacheWithoutSessionKey(&req)

	reqCtx, cancelTimeout := applyRequestTimeout(c.Request.Context(), req.Timeout)
	if cancelTimeout != nil {
		defer cancelTimeout()
	}
	c.Request = c.Request.WithContext(reqCtx)
	if req.Timeout != nil {
		c.Set("request_timeout", req.Timeout)
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	if ns := sleepNamespaceFromModelRef(req.Model); ns != "" {
		req.Options = withDefaultSleepNamespace(req.Options, ns)
	}
	if served, err := applyModelAlias(c, req.Model); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Model = served
	}

	if routed, dec, err := s.applyRouterRewrite(c.Request.Context(), req.Model, chatRouteSignals(c, &req)); err != nil {
		c.AbortWithStatusJSON(http.StatusServiceUnavailable, gin.H{"error": err.Error()})
		return
	} else if dec != nil {
		req.Model = routed
		stampRouterHeaders(c, dec)
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	if modelRef.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, gin.H{"error": errCloudUseOpenAICompat})
		return
	}

	name := modelRef.Name

	name, err = getExistingName(name)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}

	m, err := GetModel(name.String())
	if err != nil {
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	if modelRef.Source == modelSourceLocal && m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	// expire the runner
	if len(req.Messages) == 0 && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	if msg := textRouteBlock(m); msg != "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": msg})
		return
	}

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusForbidden, gin.H{"error": errCloudModelsNotSupported})
		return
	}

	// Native VLM: expand Videos before chatPrompt so the rendered prompt and llm.ImageData list match.
	// ResolveVideoPolicy here (not inside modality) so one policy value crosses preflight + expand.
	// ChatRequestHasVideoPayload includes pre-expanded video_spans — not only raw videos[] — so
	// SGLang-style clients cannot skip capability checks or video preflight before load/ffmpeg.
	// SGLang #32914: still images alone must also CheckCapabilities(vision) — previously only
	// video/audio gated; text-only models returned 200 with nonsense for image_url.
	hasVideo := modality.ChatRequestHasVideoPayload(&req)
	hasImages := false
	hasAudio := false
	for _, msg := range req.Messages {
		if len(msg.Images) > 0 || len(msg.PaddedInputIDs) > 0 {
			hasImages = true
		}
		if len(msg.AudioClips) > 0 {
			hasAudio = true
		}
	}
	if hasVideo {
		if err := m.CheckCapabilities(model.CapabilityVision, model.CapabilityVideo); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	} else if hasImages {
		if err := m.CheckCapabilities(model.CapabilityVision); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}
	if hasAudio {
		if err := m.CheckCapabilities(model.CapabilityAudio); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	policy := modality.ResolveVideoPolicy(m.Config)
	if req.Options == nil {
		req.Options = map[string]any{}
	}
	for k, v := range m.Options {
		if _, ok := req.Options[k]; !ok {
			req.Options[k] = v
		}
	}
	if hasVideo || hasAudio {
		opts, err := s.modelOptions(m, req.Options)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if err := modality.PreflightVideoVisionBudget(policy, opts.NumCtx, &req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if err := modality.PreflightMllamaSingleImage(policy, m.Config.ModelFamilies, &req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}
	imgLim, vidLim, audLim := envconfig.LimitMMDataPerRequest()
	if err := modality.PreflightLimitMMDataPerRequest(modality.LimitMMDataPerRequest{
		Image: imgLim, Video: vidLim, Audio: audLim,
	}, &req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	// WHY before ffmpeg: cheap hint for misconfigured SGLang clients; preprocessed preflight
	// catches invalid tensor shapes before ViT/subprocess work.
	modality.WarnPrefixMMCacheWithoutSessionKey(&req)
	if err := modality.PreflightPreprocessedInputs(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// SGLang #31832: demux WebM/MP4 input_audio containers to WAV before prompt flatten.
	if err := modality.ExpandAudioClipsInChatRequest(c.Request.Context(), &req); err != nil {
		c.JSON(modality.MediaHTTPStatus(err), gin.H{"error": err.Error()})
		return
	}
	// Omni hears the video's soundtrack. Vision-only models stay frames.
	if hasVideo && m.CheckCapabilities(model.CapabilityAudio) == nil {
		if err := modality.AttachVideoSoundtracks(c.Request.Context(), &req); err != nil {
			c.JSON(modality.MediaHTTPStatus(err), gin.H{"error": err.Error()})
			return
		}
		if err := modality.PreflightLimitMMDataPerRequest(modality.LimitMMDataPerRequest{
			Image: imgLim, Video: vidLim, Audio: audLim,
		}, &req); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}
	// SGLang #31417: client media → 400; missing ffmpeg / host IO → 500.
	if err := modality.ExpandVideosInChatRequest(c.Request.Context(), policy, &req); err != nil {
		c.JSON(modality.MediaHTTPStatus(err), gin.H{"error": err.Error()})
		return
	}
	if modality.ChatRequestHasMultimodalPayload(&req) {
		modality.LogViTEmbedCacheSizing(req.Messages)
	}
	var mmTokenEstimate modality.MultimodalTokenEstimate
	if modality.ChatRequestHasMultimodalPayload(&req) {
		mmTokenEstimate = modality.EstimateMultimodalTokens(policy, &req)
		if mmTokenEstimate.HasValues() {
			recordInferenceMultimodalEstimate(c, mmTokenEstimate.ImageTokens, mmTokenEstimate.VideoTokens, mmTokenEstimate.AudioTokens)
		}
	}

	caps := []model.Capability{model.CapabilityCompletion}
	if len(req.Tools) > 0 {
		caps = append(caps, model.CapabilityTools)
	}

	thinkingMeta := m.genericThinking()
	if thinkingMeta == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}
	if shouldUseHarmony(m) && req.Think != nil && req.Think.IsString() && req.Think.String() == "max" {
		req.Think = &api.ThinkValue{Value: "high"}
	}
	req.Think = renderers.ResolveThinking(req.Think, thinkingMeta)

	modelCaps := m.Capabilities()
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
		if req.Think == nil && thinkingMeta == nil {
			req.Think = &api.ThinkValue{Value: false}
		}
	} else {
		if req.Think != nil && req.Think.Bool() {
			// Clients may retain thinking settings when switching models.
			if _, ok := c.Get("relax_thinking"); ok {
				slog.Warn("model does not support thinking, relaxing thinking to nil", "model", req.Model)
				req.Think = nil
			} else if req.ThinkFromAlias {
				// Harness aliases on a non-thinking model are no-ops (minefield ceiling/stream probes).
				req.Think = nil
			} else if _, ok := c.Get("think_from_alias"); ok {
				req.Think = nil
			} else {
				c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
				return
			}
		}
	}

	if err := applyThinkingGate(&req.Think); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// Reuse resolved thinking for server-side tool follow-ups.
	if w, ok := c.Writer.(interface{ SetThinking(*api.ThinkValue) }); ok {
		w.SetThinking(req.Think)
	}

	streaming := req.Stream == nil || *req.Stream
	var streamCh chan any
	if streaming {
		streamCh = make(chan any, 32)
	}
	statusWriter := func(ctx context.Context, ch chan<- any, _ string, status, detail string, pos, depth int) {
		writeChatStatus(ctx, ch, req.Model, status, detail, pos, depth)
	}

	chatRoute := "chat"
	if c.Request.URL != nil && strings.HasPrefix(c.Request.URL.Path, "/v1/") {
		chatRoute = "openai"
	}
	chatModality := mlxModalityFromChat(&req)
	if req.Options == nil {
		req.Options = map[string]any{}
	}
	chatHints := mlxScheduleHints{
		Route:    chatRoute,
		Modality: chatModality,
		Stream:   streaming,
	}
	ensureQoSDefaults(req.Options, chatHints)
	schedCtx := ctxWithMLXScheduleHints(c.Request.Context(), chatHints)

	// WHY before beginChatStream: once the stream commits HTTP 200, capability 400s
	// can only ride as NDJSON error chunks (looks like success to many clients).
	if err := m.CheckCapabilities(caps...); err != nil {
		if errors.Is(err, errCapabilityCompletion) {
			c.JSON(http.StatusBadRequest, gin.H{"error": textSurfaceWrongModalityMessage(m, req.Model, "chat")})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// DebugRenderOnly: render template without loading a runner. Must come before
	// scheduleRunner so that debug chat requests never block on GPU scheduling.
	if req.DebugRenderOnly {
		debugMsgs := append(m.Messages, req.Messages...)
		debugOpts, err := s.modelOptions(m, req.Options)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if len(req.Messages) > 0 && req.Messages[0].Role != "system" && m.System != "" {
			debugMsgs = append([]api.Message{{Role: "system", Content: m.System}}, debugMsgs...)
		}
		debugMsgs = filterThinkTags(debugMsgs, m)
		debugMsgs = preservePriorThinkingForRender(debugMsgs, req.Think)
		debugTools := req.Tools
		if parserName := resolveParserName(m); parserName != "" {
			if p := parsers.ParserForName(parserName); p != nil {
				var lastMsg *api.Message
				if len(debugMsgs) > 0 {
					lastMsg = &debugMsgs[len(debugMsgs)-1]
				}
				debugTools = p.Init(req.Tools, lastMsg, req.Think)
			}
		}
		// truncate=false avoids runner/tokenizer calls; opts still controls prompt
		// additions such as output-budget guidance and must match real inference.
		prompt, images, _, _, _, err := chatPrompt(withContinueFinal(c.Request.Context(), req.ContinueFinalMessage), m, nil, &debugOpts, debugMsgs, debugTools, req.Think, false, 0, nil)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(images),
			},
		})
		return
	}

	// WHY before scheduleRunner: cold MLX loads can exceed client read timeouts;
	// keepalives must cover WaitUntilRunning, not only post-ready prefill.
	var streamKeepalive *chatStreamSession
	if streaming {
		streamKeepalive = beginChatStream(c, streamCh, req.Model)
	}

	r, m, opts, ggmlCtx, releaseQoS, err := s.scheduleRunner(schedCtx, name.String(), caps, req.Options, req.KeepAlive, req.Shift, streamCh, statusWriter)
	if errors.Is(err, errCapabilityCompletion) {
		msg := textSurfaceWrongModalityMessage(m, req.Model, "chat")
		abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusBadRequest, msg)
		return
	} else if err != nil {
		status := scheduleErrorStatus(err)
		if streamKeepalive != nil {
			abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, status, err.Error())
			return
		}
		handleScheduleError(c, req.Model, err)
		return
	}
	// The stream, including the park at the end of the turn, has to
	// finish before the slot is released. Ending it on the way into the
	// handler let the next request start while this prefix was still
	// only in memory, and the 90s cooldown was counted from the start
	// of the prefill instead of from the reply.
	defer func() {
		if streamKeepalive != nil {
			streamKeepalive.Wait()
		}
		releaseQoS()
	}()

	checkpointLoaded := time.Now()
	logInferencePhase(c, "runner_ready", req.Model, checkpointStart)

	if len(req.Messages) == 0 {
		if streamKeepalive != nil {
			streamKeepalive.StopKeepalive()
			streamCh <- api.ChatResponse{
				Model:      req.Model,
				CreatedAt:  time.Now().UTC(),
				Message:    api.Message{Role: "assistant"},
				Done:       true,
				DoneReason: "load",
			}
			close(streamCh)
			return
		}
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	msgs := append(m.Messages, req.Messages...)
	if req.Messages[0].Role != "system" && m.System != "" {
		msgs = append([]api.Message{{Role: "system", Content: m.System}}, msgs...)
	}
	origin := len(msgs) - len(req.Messages)
	if origin < 0 {
		origin = 0
	}
	msgs = filterThinkTags(msgs, m)
	msgs = preservePriorThinkingForRender(msgs, req.Think)

	var compressionMeta *api.ChatCompressionMeta
	// elide_from is relative to req.Messages; origin is Modelfile/system prepend.
	msgs, compressionMeta, cerr := applyChatCompressionForRequest(c.Request.Context(), &req, msgs, opts.NumCtx, name.String(), origin, s.summarizeChatHead)
	if isChatCompressOverflow(cerr) {
		abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusRequestEntityTooLarge, cerr.Error())
		return
	}
	if cerr != nil {
		slog.Error("chat compression error", "error", cerr)
		abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, cerr.Error())
		return
	}
	if compressionMeta != nil {
		c.Header("X-Zerollama-Compressed", "1")
	}

	paddedLayoutPlan := modality.PaddedLayoutConsumePlanForChat(
		resolveRendererName(m), m.Config.ModelFamilies, msgs, renderers.RenderImgTags,
	)

	if shouldUseHarmony(m) && m.Config.Parser == "" {
		m.Config.Parser = "harmony"
	}

	var builtinParser parsers.Parser
	processedTools := req.Tools

	parserName := resolveParserName(m)
	if parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			// Determine last message for chat prefill
			var lastMessage *api.Message
			if len(msgs) > 0 {
				lastMessage = &msgs[len(msgs)-1]
			}
			// Initialize parser and get processed tools
			processedTools = builtinParser.Init(req.Tools, lastMessage, req.Think)
		}
	}

	truncate := req.Truncate == nil || *req.Truncate
	tokenBudget, detok := chatPromptLimits(m, opts, truncate, r.ContextLength(), r.Detokenize)
	chatCtx := withPromptCacheKey(c.Request.Context(), modality.ExtractPromptCacheKey(req.Options))
	chatCtx = withContinueFinal(chatCtx, req.ContinueFinalMessage)
	prompt, images, messagesDropped, promptTokens, originalPromptTokens, err := chatPrompt(chatCtx, m, r.Tokenize, opts, msgs, processedTools, req.Think, truncate, tokenBudget, detok)
	if err != nil {
		slog.Error("chat prompt error", "error", err)
		abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
		return
	}
	parsers.SeedFromPrompt(builtinParser, prompt)

	completionPromptTokens := mlxCompletionPromptTokens(m, promptTokens)
	paddedLayoutConsume := ""
	// WHY propagate mode without paddedIDs: splice failure downgrades to
	// deferred_multimodal_history for logs/access metrics even when inject ids are absent.
	paddedIDs, mode := ggmlPaddedCompletionPromptTokens(c.Request.Context(), m, r.Tokenize, prompt, msgs, paddedLayoutPlan)
	if mode != paddedLayoutPlan.Mode {
		paddedLayoutPlan.Mode = mode
	}
	if len(paddedIDs) > 0 {
		completionPromptTokens = paddedIDs
		paddedLayoutConsume = string(mode)
	}
	gemma4PaddedMedia := llmGemma4PaddedMediaSchedule(paddedLayoutConsume, msgs)
	if paddedLayoutPlan.Active {
		modality.LogPaddedLayoutRunnerStub(req.Model, paddedLayoutPlan.Stub, paddedLayoutPlan.Mode)
		recordInferencePaddedLayout(c, paddedLayoutPlan.Stub.Len, string(paddedLayoutPlan.Mode))
	}

	checkpointPromptReady := time.Now()
	logInferencePhase(c, "prompt_ready", req.Model, checkpointLoaded)
	logLargeMLXPromptIfNeeded(m, promptTokens, opts)
	recordInferencePromptSize(c, len(promptTokens), originalPromptTokens, messagesDropped)

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		dbg := &api.DebugInfo{
			RenderedTemplate: prompt,
			ImageCount:       len(images),
		}
		if paddedLayoutPlan.Active {
			dbg.PaddedInputIDsLen = paddedLayoutPlan.Stub.Len
			dbg.PaddedLayoutConsume = string(paddedLayoutPlan.Mode)
		}
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:       req.Model,
			CreatedAt:   time.Now().UTC(),
			DebugInfo:   dbg,
			Compression: compressionMeta,
		})
		return
	}

	var thinkingState *thinking.Parser
	openingTag, closingTag := thinking.TagsForModel(m.Config.ModelFamily, m.Template.Template)
	if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
		thinkingState = &thinking.Parser{
			OpeningTag: openingTag,
			ClosingTag: closingTag,
		}
		thinkingState.SeedFromPrompt(prompt)
	}

	var toolParser *tools.Parser
	if len(req.Tools) > 0 && (builtinParser == nil || !builtinParser.HasToolSupport()) {
		toolParser = tools.NewParser(m.Template.Template, req.Tools)
	}

	ch := streamCh
	if ch == nil {
		ch = make(chan any)
	}
	runnerTokenize := r.Tokenize
	runnerDetokenize := r.Detokenize
	go func() {
		var sentDone bool
		defer func() {
			if streamKeepalive != nil {
				streamKeepalive.StopKeepalive()
			}
			// A missing done line is a failed turn. Stop-with-empty-body is what
			// Hermes records as "no reply" and does not retry as an error.
			// Nil Stream still streams. Explicit false is one JSON body, and
			// that body must not be HTTP 200 with an empty assistant message.
			if !sentDone {
				msg, status := missingDoneStreamError(c.Request.Context().Err())
				slog.Warn("chat stream closed without done chunk",
					"model", req.Model,
					"client_canceled", c.Request.Context().Err() != nil,
				)
				finishChatWithError(c, ch, req.Model, &sentDone, msg, status, inferenceErrorExtra{})
			}
			close(ch)
		}()
		// Store the sent IDs before prefill. A client that gives up
		// mid-prompt retries with a fresh tokenize; that diverges from
		// the checkpoint, and the parked prefix is then freed.
		if len(completionPromptTokens) > 0 {
			rememberMLXPromptChain(m, req.Options, prompt, msgs, completionPromptTokens, runnerTokenize, runnerDetokenize)
		}

		firstToken := true
		var firstTokenAt time.Time
		parallelEmitted := 0
		var tb strings.Builder

		// sets up new context given parent context per request
		ctx, cancel := context.WithCancel(c.Request.Context())
		var parserErr error
		// Soft mid-stream preempt (M15f): interactive may cancel this ctx.
		if s.sched != nil {
			s.sched.mlxGate.bindPreemptCancel(schedulerModelKey(m), modality.ExtractPromptCacheKey(req.Options), cancel)
		}
		err := r.Completion(ctx, func() llm.CompletionRequest {
			chatCompletion := llm.CompletionRequest{
				Prompt:              prompt,
				PromptTokens:        completionPromptTokens,
				PaddedLayoutConsume: paddedLayoutConsume,
				Images:              images,
				Format:              req.Format,
				Options:             opts,
				Shift:               req.Shift == nil || *req.Shift,
				Truncate:            truncate,
				PreservedTokens:     preservedTokensForCompletion(builtinParser),
				ToolCallTag:         toolCallTagForCompletion(toolParser),
				LeadingBOS:          leadingBOSForModel(m),
				ThinkingClose:       thinkingCloseForCompletion(builtinParser, thinkingState),
				Logprobs:            req.Logprobs,
				TopLogprobs:         req.TopLogprobs,
				PromptCacheKey:      modality.ExtractPromptCacheKey(req.Options),
				CacheReset:          chatOptionsCacheReset(req.Options),
				PromptStableLen:     mlxPromptStableLen(m, modality.ExtractPromptCacheKey(req.Options), prompt, completionPromptTokens, runnerTokenize, runnerDetokenize),
				SessionViTOverlay:   modality.SessionViTOverlayEnabled(req.Options),
				Gemma4PaddedMedia:   gemma4PaddedMedia,
			}
			applySpecFlags(&chatCompletion, req.Options, req.EnablePLD, req.EnableMTP, req.EnableDrafter)
			return chatCompletion
		}(), func(r llm.CompletionResponse) {
			if emitMLXPrefillStatus(ctx, ch, req.Model, r.PrefillProcessed, r.PrefillTotal, r.Content, r.Done) {
				return
			}
			if firstToken {
				firstToken = false
				firstTokenAt = time.Now()
				if streamKeepalive != nil {
					streamKeepalive.StopKeepalive()
				}
				logInferencePhase(c, "first_token", req.Model, checkpointPromptReady)
			}
			metrics := api.Metrics{
				PromptEvalCount:            r.PromptEvalCount,
				PromptEvalDuration:         r.PromptEvalDuration,
				EvalCount:                  r.EvalCount,
				EvalDuration:               r.EvalDuration,
				CachedPromptTokens:         r.PromptEvalCachedCount,
				CachedTokensHost:           r.PromptEvalCachedHost,
				CachedTokensStorage:        r.PromptEvalCachedStorage,
				CachedTokensStorageBackend: r.PromptEvalCachedStorageBackend,
				CacheCreationTokens:        r.PromptEvalCacheCreationCount,
			}
			if mmTokenEstimate.HasValues() {
				metrics.ImageTokens = mmTokenEstimate.ImageTokens
				metrics.VideoTokens = mmTokenEstimate.VideoTokens
				metrics.AudioTokens = mmTokenEstimate.AudioTokens
			}
			res := api.ChatResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				Message:   api.Message{Role: "assistant", Content: r.Content},
				Done:      r.Done,
				Metrics:   metrics,
				Logprobs:  toAPILogprobs(r.Logprobs),
			}

			if r.Done {
				res.DoneReason = r.DoneReason.String()
				if r.PreemptedReason != "" {
					res.PreemptedReason = r.PreemptedReason
				}
				if r.FinishDetails != "" {
					res.FinishDetails = &api.FinishDetails{Type: r.FinishDetails}
				}
				if r.StopSequence != "" {
					res.StopSequence = r.StopSequence
				}
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
				applyPromptTruncation(&res, r, messagesDropped, originalPromptTokens)
				applyGgmlNumCtxChatResponse(&res, ggmlCtx)
				if compressionMeta != nil {
					res.Compression = compressionMeta
				}
				rememberMLXPromptChain(m, req.Options, prompt, msgs, completionPromptTokens, runnerTokenize, runnerDetokenize)
				recordInferenceCompletionDetails(c, res.DoneReason, r.PromptEvalCount, r.EvalCount, r.PromptEvalCachedCount, r.PromptEvalCachedHost, r.PromptEvalCachedStorage, r.PromptEvalCachedStorageBackend)
				stopKind := r.StopKind
				if stopKind == "" {
					stopKind = inferenceStopKind(res.DoneReason, r.FinishDetails, r.StopSequence)
				}
				recordInferenceStopKind(c, stopKind, r.StopSequence, r.FinishDetails)
				if r.OriginalPromptTokens > 0 {
					recordInferencePromptSize(c, r.PromptEvalCount, r.OriginalPromptTokens, messagesDropped)
				}
				sentDone = true
			}

			if builtinParser != nil {
				slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser input", "parser", m.Config.Parser, "content", r.Content)

				content, thinking, toolCalls, err := builtinParser.Add(r.Content, r.Done)
				if err != nil {
					parserErr = err
					cancel()
					return
				}

				res.Message.Content = content
				res.Message.Thinking = thinking
				for i := range toolCalls {
					toolCalls[i].ID = toolCallId()
				}
				toolCalls = finishToolCalls(toolCalls, req, &parallelEmitted)
				res.Message.ToolCalls = toolCalls

				tb.WriteString(thinking)

				if res.Message.Content != "" || res.Message.Thinking != "" || len(res.Message.ToolCalls) > 0 || r.Done || len(res.Logprobs) > 0 {
					slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser output", "parser", m.Config.Parser, "content", content, "thinking", thinking, "toolCalls", toolCalls, "done", r.Done)
					if r.Done {
						applyEmptyGenClassifyChat(&res, opts.NumPredict, !checkpointLoaded.IsZero())
					}
					if !deliverStreamChunk(ctx, ch, res) {
						return
					}
				} else {
					slog.Log(context.TODO(), logutil.LevelTrace, "builtin parser empty output", "parser", m.Config.Parser)
				}
				return
			}

			if thinkingState != nil {
				thinkingContent, remainingContent := thinkingState.AddContent(res.Message.Content)
				if thinkingContent == "" && remainingContent == "" && !r.Done {
					// need to accumulate more to decide what to send
					return
				}
				res.Message.Thinking = thinkingContent
				tb.WriteString(thinkingContent)
				res.Message.Content = remainingContent
			}

			if len(req.Tools) > 0 {
				toolCalls, content := toolParser.Add(res.Message.Content)
				if len(content) > 0 {
					res.Message.Content = content
				} else if len(toolCalls) > 0 {
					for i := range toolCalls {
						toolCalls[i].ID = toolCallId()
					}
					toolCalls = finishToolCalls(toolCalls, req, &parallelEmitted)
					res.Message.ToolCalls = toolCalls
					res.Message.Content = ""
				} else if res.Message.Thinking != "" {
					// don't return, fall through to send
				} else {
					//  Send logprobs while content is being buffered by the parser for tool calls
					if len(res.Logprobs) > 0 && !r.Done {
						logprobRes := res
						logprobRes.Message.Content = ""
						logprobRes.Message.ToolCalls = nil
						if !deliverStreamChunk(ctx, ch, logprobRes) {
							return
						}
					}

					if r.Done {
						res.Message.Content = toolParser.Content()
						// Content was held until Done. An empty body with
						// done_reason stop is the Hermes "no reply".
						applyEmptyGenClassifyChat(&res, opts.NumPredict, !checkpointLoaded.IsZero())
						if !deliverStreamChunk(ctx, ch, res) {
							return
						}
					}
					return
				}
			}

			if r.Done && usesQwenStyleChat(m) {
				res.Message.Content = sanitizeAssistantContent(res.Message.Content)
				res.Message.Thinking = sanitizeAssistantThinking(res.Message.Thinking)
			}

			if r.Done {
				applyEmptyGenClassifyChat(&res, opts.NumPredict, !checkpointLoaded.IsZero())
			}
			if !deliverStreamChunk(ctx, ch, res) {
				return
			}
		})
		if parserErr != nil {
			finishChatWithError(c, ch, req.Model, &sentDone, parserErr.Error(), http.StatusInternalServerError,
				errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero()))
			return
		}
		if err != nil {
			if isContextCanceled(err) && s.maybeEnqueueChatPreempted(
				c.Request.Context(), ch, m, req.Options, req.Model, "", tb.String(), &sentDone,
				checkpointStart, checkpointLoaded, ggmlCtx,
			) {
				return
			}
			slog.Error("chat completion failed",
				"model", req.Model,
				"error", err,
				"client_canceled", c.Request.Context().Err() != nil,
			)
			extra := errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero())
			var serr api.StatusError
			if errors.As(err, &serr) {
				finishChatWithError(c, ch, req.Model, &sentDone, serr.ErrorMessage, serr.StatusCode, extra)
			} else {
				finishChatWithError(c, ch, req.Model, &sentDone, err.Error(), 0, extra)
			}
			return
		}
	}()

	if req.Stream != nil && !*req.Stream {
		var resp api.ChatResponse
		var toolCalls []api.ToolCall
		var allLogprobs []api.Logprob
		var sbThinking strings.Builder
		var sbContent strings.Builder
		for rr := range ch {
			switch t := rr.(type) {
			case api.ChatResponse:
				sbThinking.WriteString(t.Message.Thinking)
				sbContent.WriteString(t.Message.Content)
				resp = t
				if len(req.Tools) > 0 {
					toolCalls = append(toolCalls, t.Message.ToolCalls...)
				}
				// Accumulate logprobs from all chunks for non-streaming response
				if len(t.Logprobs) > 0 {
					allLogprobs = append(allLogprobs, t.Logprobs...)
				}
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, gin.H{"error": msg})
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "unexpected response"})
				return
			}
		}

		resp.Message.Content = applyLoopTrim(sanitizeAssistantContent(sbContent.String()), resp.FinishDetails)
		resp.Message.Thinking = sanitizeAssistantThinking(sbThinking.String())
		resp.Logprobs = allLogprobs

		if len(toolCalls) > 0 {
			resp.Message.ToolCalls = toolCalls
		}

		c.JSON(http.StatusOK, resp)
		return
	}

	if streamKeepalive == nil {
		streamResponse(c, ch)
	}
}
