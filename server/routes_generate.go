// GenerateHandler serves POST /api/generate (split from server/routes.go, R5).
package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
)

func (s *Server) GenerateHandler(c *gin.Context) {
	checkpointStart := time.Now()

	body, err := io.ReadAll(c.Request.Body)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	// Trap 77: reject invented top-level keys on native /api/generate (parity with /api/chat).
	if err := api.CheckUnknownGenerateFields(body); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	c.Request.Body = io.NopCloser(bytes.NewReader(body))

	var req api.GenerateRequest
	if err := c.ShouldBindJSON(&req); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if err := api.ApplyGenerateThinkingAliases(&req); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	EnsureGeneratePromptCacheKey(&req)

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

	if routed, dec, err := s.applyRouterRewrite(c.Request.Context(), req.Model, generateRouteSignals(c, &req)); err != nil {
		c.AbortWithStatusJSON(http.StatusServiceUnavailable, gin.H{"error": err.Error()})
		return
	} else if dec != nil {
		req.Model = routed
		stampRouterHeaders(c, dec)
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}

	if modelRef.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, gin.H{"error": errCloudUseOpenAICompat})
		return
	}

	name := modelRef.Name

	// We cannot currently consolidate this into GetModel because all we'll
	// induce infinite recursion given the current code structure.
	name, err = getExistingName(name)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	m, err := GetModel(name.String())
	if err != nil {
		switch {
		case errors.Is(err, fs.ErrNotExist):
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

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusForbidden, gin.H{"error": errCloudModelsNotSupported})
		return
	}

	// Unload without scheduling a runner (zerollama stop, keep_alive:0 preload eviction).
	// Why not scheduleRunner: that would increment refCount and reload; we only expire.
	if req.Prompt == "" && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Response:   "",
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	if msg := textRouteBlock(m); msg != "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": msg})
		return
	}

	// Handle image generation models
	if slices.Contains(m.Capabilities(), model.CapabilityImage) {
		s.handleImageGenerate(c, req, name.String(), checkpointStart)
		return
	}

	if req.Raw && (req.Template != "" || req.System != "" || len(req.Context) > 0) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "raw mode does not support template, system, or context"})
		return
	}

	thinkingMeta := m.genericThinking()
	if thinkingMeta == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}
	req.Think = renderers.ResolveThinking(req.Think, thinkingMeta)

	// Default think=false when the model has no advertised thinking metadata.
	// Why order matters: Init previously ran with Think=nil. For PARSER
	// qwen3-thinking, nil → defaultThinking=true → CollectingThinking, so
	// /api/generate answers landed in Thinking with empty Response (harness
	// trap 12/64 / milkey-class). See docs/runbooks/doctor-model-repair.md.
	modelCaps := m.Capabilities()
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		if req.Think == nil && thinkingMeta == nil {
			req.Think = &api.ThinkValue{Value: false}
		}
	} else if req.Think != nil && req.Think.Bool() {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
		return
	}

	if err := applyThinkingGate(&req.Think); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	var builtinParser parsers.Parser
	if shouldUseHarmony(m) && m.Config.Parser == "" {
		m.Config.Parser = "harmony"
	}

	parserName := resolveParserName(m)
	if thinkingMeta == nil && !req.Raw && parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			builtinParser.Init(nil, nil, req.Think)
		}
	}

	caps := []model.Capability{model.CapabilityCompletion}
	// Prompt-only templates ignore .Suffix; WrapFIM still infills. Require
	// insert only when the template itself implements FIM.
	if req.Suffix != "" && m.Template != nil && m.Template.Contains("Suffix") {
		caps = append(caps, model.CapabilityInsert)
	}

	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
	}

	if thinkingMeta != nil && !req.Raw && parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			builtinParser.Init(nil, nil, req.Think)
		}
	}

	// SGLang #32914: reject images on text-only generate before scheduleRunner.
	if len(req.Images) > 0 {
		if err := m.CheckCapabilities(model.CapabilityVision); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	// DebugRenderOnly for the legacy template path: render without loading a runner.
	// Must come before scheduleRunner so debug generate never blocks on GPU scheduling.
	// Native chat-template / Context / Suffix paths still need a runner (Detokenize /
	// ApplyChatTemplate) and fall through.
	if req.DebugRenderOnly && req.Context == nil && req.Suffix == "" {
		if req.Raw {
			c.JSON(http.StatusOK, api.GenerateResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				DebugInfo: &api.DebugInfo{
					RenderedTemplate: req.Prompt,
					ImageCount:       len(req.Images),
				},
			})
			return
		}
		if resolveRendererName(m) != "" && req.Template == "" {
			var msgs []api.Message
			if req.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: req.System})
			} else if m.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: m.System})
			}
			if req.Context == nil {
				msgs = append(msgs, m.Messages...)
			}
			userMsg := api.Message{Role: "user", Content: req.Prompt}
			for _, i := range req.Images {
				userMsg.Images = append(userMsg.Images, i)
			}
			msgs = append(msgs, userMsg)
			prompt, images, _, _, _, err := chatPrompt(c.Request.Context(), m, nil, nil, msgs, []api.Tool{}, req.Think, false, 0, nil)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
			c.JSON(http.StatusOK, api.GenerateResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				DebugInfo: &api.DebugInfo{
					RenderedTemplate: prompt,
					ImageCount:       len(images),
				},
			})
			return
		}
		if !m.HasChatTemplate || chatModeForModel(m) != chatExecutionModeNative || req.Template != "" {
			tmpl := m.Template
			if req.Template != "" {
				parsed, parseErr := template.Parse(req.Template)
				if parseErr != nil {
					c.JSON(http.StatusInternalServerError, gin.H{"error": parseErr.Error()})
					return
				}
				tmpl = parsed
			}
			debugPrompt := req.Prompt
			var debugImages []llm.ImageData
			for idx, i := range req.Images {
				debugImages = append(debugImages, llm.ImageData{ID: idx, Data: i})
				imgTag := fmt.Sprintf("[img-%d]", idx)
				if !strings.Contains(debugPrompt, "[img]") {
					debugPrompt = imgTag + debugPrompt
				} else {
					debugPrompt = strings.Replace(debugPrompt, "[img]", imgTag, 1)
				}
			}
			var vals template.Values
			if req.System != "" {
				vals.Messages = append(vals.Messages, api.Message{Role: "system", Content: req.System})
			} else if m.System != "" {
				vals.Messages = append(vals.Messages, api.Message{Role: "system", Content: m.System})
			}
			vals.Messages = append(vals.Messages, api.Message{Role: "user", Content: debugPrompt})
			vals.Think = req.Think != nil && req.Think.Bool()
			if req.Think != nil {
				vals.ThinkLevel = req.Think.String()
				vals.IsThinkSet = true
			}
			var b bytes.Buffer
			if err := tmpl.Execute(&b, vals); err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
			c.JSON(http.StatusOK, api.GenerateResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				DebugInfo: &api.DebugInfo{
					RenderedTemplate: b.String(),
					ImageCount:       len(debugImages),
				},
			})
			return
		}
		// Fall through to scheduleRunner for native chat template path.
	}

	streaming := req.Stream == nil || *req.Stream
	var streamCh chan any
	if streaming {
		streamCh = make(chan any, 32)
	}
	statusWriter := func(ctx context.Context, ch chan<- any, _ string, status, detail string, pos, depth int) {
		writeGenerateStatus(ctx, ch, req.Model, status, detail, pos, depth)
	}

	schedCtx := ctxWithMLXScheduleHints(c.Request.Context(), mlxScheduleHints{
		Route:  "generate",
		Stream: streaming,
	})

	// WHY before beginChatStream: once the stream commits HTTP 200, capability 400s
	// can only ride as NDJSON error chunks (looks like success to many clients).
	if err := m.CheckCapabilities(caps...); err != nil {
		if errors.Is(err, errCapabilityCompletion) {
			c.JSON(http.StatusBadRequest, gin.H{"error": textSurfaceWrongModalityMessage(m, req.Model, "generate")})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// WHY before scheduleRunner: cold MLX loads can exceed client read timeouts;
	// keepalives must cover WaitUntilRunning, not only post-ready prefill.
	var streamKeepalive *chatStreamSession
	if streaming && !req.DebugRenderOnly {
		streamKeepalive = beginChatStream(c, streamCh, req.Model)
	}

	r, m, opts, ggmlCtx, releaseQoS, err := s.scheduleRunner(schedCtx, name.String(), caps, req.Options, req.KeepAlive, req.Shift, streamCh, statusWriter)
	if errors.Is(err, errCapabilityCompletion) {
		msg := textSurfaceWrongModalityMessage(m, req.Model, "generate")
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
	// Wait for the body before releasing the slot. The previous order
	// ended the session as the handler returned, while prefill was still
	// running, so the cooldown started too early and another request
	// could take the runner before this prefix was parked.
	defer func() {
		if streamKeepalive != nil {
			streamKeepalive.Wait()
		}
		releaseQoS()
	}()

	checkpointLoaded := time.Now()
	logInferencePhase(c, "runner_ready", req.Model, checkpointStart)

	// load the model
	if req.Prompt == "" {
		if streamKeepalive != nil {
			streamKeepalive.StopKeepalive()
			streamCh <- api.GenerateResponse{
				Model:      req.Model,
				CreatedAt:  time.Now().UTC(),
				Done:       true,
				DoneReason: "load",
			}
			close(streamCh)
			return
		}
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	if slices.Contains(m.Config.ModelFamilies, "mllama") && len(req.Images) > 1 {
		abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusBadRequest, "this model only supports one image while more than one image requested")
		return
	}

	images := make([]llm.ImageData, len(req.Images))
	for i := range req.Images {
		images[i] = llm.ImageData{ID: i, Data: req.Images[i]}
	}

	prompt := req.Prompt
	var messagesDropped int
	var promptTokens []int
	var originalPromptTokens int
	var leadingBOS string
	var generateChainMessages []api.Message
	if !req.Raw {
		tmpl := m.Template
		if req.Template != "" {
			tmpl, err = template.Parse(req.Template)
			if err != nil {
				abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
				return
			}
		}

		var values template.Values
		if req.Suffix != "" {
			values.Prompt = prompt
			values.Suffix = req.Suffix
		} else {
			var msgs []api.Message
			if req.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: req.System})
			} else if m.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: m.System})
			}

			if req.Context == nil {
				msgs = append(msgs, m.Messages...)
			}

			userMsg := api.Message{Role: "user", Content: req.Prompt}
			for _, i := range images {
				userMsg.Images = append(userMsg.Images, i.Data)
			}
			values.Messages = append(msgs, userMsg)
		}

		values.Think = req.Think != nil && req.Think.Bool()
		values.ThinkLevel = ""
		if req.Think != nil {
			values.ThinkLevel = req.Think.String()
		}
		values.IsThinkSet = req.Think != nil

		var b bytes.Buffer
		if req.Context != nil {
			slog.Warn("the context field is deprecated and will be removed in a future version of Ollama")
			s, err := r.Detokenize(c.Request.Context(), req.Context)
			if err != nil {
				abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
				return
			}
			b.WriteString(s)
		}

		// check that we're in the `api/chat`-like flow, and if so, generate the
		// prompt the same way
		// TEMP(drifkin): we should really just detect the chat-like flow and call
		// the real chat handler, but doing this as a stopgap to get renderer
		// support for generate
		if values.Messages != nil && values.Suffix == "" && req.Template == "" {
			genTruncate := req.Truncate == nil || *req.Truncate
			if m.HasChatTemplate && chatModeForModel(m) == chatExecutionModeNative {
				nativeReq, err := prepareNativeChatRequest(c.Request.Context(), m, r, opts, llm.ChatRequest{
					Messages:    values.Messages,
					Format:      req.Format,
					Options:     opts,
					Think:       req.Think,
					Shift:       req.Shift == nil || *req.Shift,
					Logprobs:    req.Logprobs,
					TopLogprobs: req.TopLogprobs,
				}, genTruncate)
				if err != nil {
					slog.Error("chat template prompt error", "error", err)
					var serr api.StatusError
					if errors.As(err, &serr) {
						abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, serr.StatusCode, serr.ErrorMessage)
					} else {
						abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
					}
					return
				}
				nativeReq.Messages, images, err = imageTaggedMessages(m, nativeReq.Messages, 0, true)
				if err != nil {
					abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
					return
				}
				prompt, err = r.ApplyChatTemplate(c.Request.Context(), nativeReq)
				if err != nil {
					var serr api.StatusError
					if errors.As(err, &serr) {
						abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, serr.StatusCode, serr.ErrorMessage)
					} else {
						abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
					}
					return
				}
				if req.Context != nil {
					b.WriteString(prompt)
					prompt = b.String()
				}
			} else {
				tokenBudget, detok := chatPromptLimits(m, opts, genTruncate, r.ContextLength(), r.Detokenize)
				genCtx := withPromptCacheKey(c.Request.Context(), modality.ExtractPromptCacheKey(req.Options))
				prompt, images, messagesDropped, promptTokens, originalPromptTokens, err = chatPrompt(genCtx, m, r.Tokenize, opts, values.Messages, []api.Tool{}, req.Think, genTruncate, tokenBudget, detok)
				generateChainMessages = values.Messages
				if err != nil {
					abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
					return
				}
				if req.Context != nil {
					b.WriteString(prompt)
					prompt = b.String()
				}
				leadingBOS = leadingBOSForModel(m)
			}
		} else {
			// legacy flow
			if err := tmpl.Execute(&b, values); err != nil {
				abortStreamingJSON(c, streamKeepalive, streamCh, req.Model, http.StatusInternalServerError, err.Error())
				return
			}

			prompt = b.String()
			prompt = renderers.ApplyNoThinkTailSuffix(prompt, resolveRendererName(m), nil, req.Think)
		}
	}

	prompt = renderers.ApplyNoThinkTailSuffix(prompt, resolveRendererName(m), nil, req.Think)

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(images),
			},
		})
		return
	}

	checkpointPromptReady := time.Now()
	logInferencePhase(c, "prompt_ready", req.Model, checkpointLoaded)
	logLargeMLXPromptIfNeeded(m, promptTokens, opts)
	recordInferencePromptSize(c, len(promptTokens), originalPromptTokens, messagesDropped)

	var thinkingState *thinking.Parser
	if builtinParser == nil {
		openingTag, closingTag := thinking.TagsForModel(m.PrimaryFamily(), m.Template.Template)
		if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
			thinkingState = &thinking.Parser{
				OpeningTag: openingTag,
				ClosingTag: closingTag,
			}
			thinkingState.SeedFromPrompt(prompt)
		}
	} else {
		parsers.SeedFromPrompt(builtinParser, prompt)
	}

	ch := streamCh
	if ch == nil {
		ch = make(chan any)
	}
	go func() {
		var sentDone bool
		// TODO (jmorganca): avoid building the response twice both here and below
		var sb strings.Builder
		defer func() {
			if streamKeepalive != nil {
				streamKeepalive.StopKeepalive()
			}
			// Nil Stream is the streaming default. An explicit false is one
			// JSON body. Either way, closing with no completion must not
			// become HTTP 200 and an empty assistant message.
			if !sentDone {
				msg, status := missingDoneStreamError(c.Request.Context().Err())
				finishGenerateWithError(c, ch, req.Model, &sentDone, msg, status, inferenceErrorExtra{})
			}
			close(ch)
		}()
		firstToken := true
		var firstTokenAt time.Time
		var parserErr error
		inferCtx, cancelPreempt := s.bindInferPreemptCancel(c.Request.Context(), m, req.Options)
		inferCtx, cancelParse := context.WithCancel(inferCtx)
		defer cancelParse()
		if cancelPreempt != nil {
			defer cancelPreempt()
		}
		ctx, cancel := context.WithCancel(inferCtx)
		defer cancel()
		var thinkingClose []string
		if !req.Raw {
			thinkingClose = thinkingCloseForCompletion(builtinParser, thinkingState)
		}
		// Store the sent IDs before the park length is measured. The length
		// is the chain the next request splices. Measuring first can park
		// a longer prefix than that chain, and the reload prefills the session.
		if len(promptTokens) > 0 {
			rememberMLXPromptChain(m, req.Options, prompt, generateChainMessages, promptTokens, r.Tokenize, r.Detokenize)
		}
		genCompletion := llm.CompletionRequest{
			Prompt:            prompt,
			PromptTokens:      mlxCompletionPromptTokens(m, promptTokens),
			Images:            images,
			Format:            req.Format,
			Options:           opts,
			Shift:             req.Shift == nil || *req.Shift,
			Truncate:          req.Truncate == nil || *req.Truncate,
			PreservedTokens:   preservedTokensForCompletion(builtinParser),
			LeadingBOS:        leadingBOS,
			ThinkingClose:     thinkingClose,
			Logprobs:          req.Logprobs,
			TopLogprobs:       req.TopLogprobs,
			PromptCacheKey:    modality.ExtractPromptCacheKey(req.Options),
			CacheReset:        chatOptionsCacheReset(req.Options),
			PromptStableLen:   mlxPromptStableLen(m, modality.ExtractPromptCacheKey(req.Options), prompt, promptTokens, r.Tokenize, r.Detokenize),
			SessionViTOverlay: modality.SessionViTOverlayEnabled(req.Options),
		}
		applySpecFlags(&genCompletion, req.Options, req.EnablePLD, req.EnableMTP, req.EnableDrafter)
		if err := r.Completion(ctx, genCompletion, func(cr llm.CompletionResponse) {
			if emitMLXPrefillGenerateStatus(ctx, ch, req.Model, cr.PrefillProcessed, cr.PrefillTotal, cr.Content, cr.Done) {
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
			res := api.GenerateResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				Response:  cr.Content,
				Done:      cr.Done,
				Metrics: api.Metrics{
					PromptEvalCount:            cr.PromptEvalCount,
					PromptEvalDuration:         cr.PromptEvalDuration,
					EvalCount:                  cr.EvalCount,
					EvalDuration:               cr.EvalDuration,
					CachedPromptTokens:         cr.PromptEvalCachedCount,
					CachedTokensHost:           cr.PromptEvalCachedHost,
					CachedTokensStorage:        cr.PromptEvalCachedStorage,
					CachedTokensStorageBackend: cr.PromptEvalCachedStorageBackend,
					CacheCreationTokens:        cr.PromptEvalCacheCreationCount,
				},
				Logprobs: toAPILogprobs(cr.Logprobs),
			}

			if builtinParser != nil {
				content, thinking, toolCalls, err := builtinParser.Add(cr.Content, cr.Done)
				if err != nil {
					parserErr = err
					cancelParse()
					return
				}
				res.Response = sanitizeAssistantContent(content)
				res.Thinking = sanitizeAssistantThinking(thinking)
				if cr.Done && len(toolCalls) > 0 {
					res.ToolCalls = toolCalls
				}
			} else if thinkingState != nil {
				thinking, content := thinkingState.AddContent(cr.Content)
				res.Thinking = sanitizeAssistantThinking(thinking)
				res.Response = sanitizeAssistantContent(content)
			}

			if _, err := sb.WriteString(cr.Content); err != nil {
				finishGenerateWithError(c, ch, req.Model, &sentDone, err.Error(), 0,
					errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero()))
			}

			if cr.Done {
				res.DoneReason = cr.DoneReason.String()
				if cr.PreemptedReason != "" {
					res.PreemptedReason = cr.PreemptedReason
				}
				if cr.FinishDetails != "" {
					res.FinishDetails = &api.FinishDetails{Type: cr.FinishDetails}
				}
				if cr.StopSequence != "" {
					res.StopSequence = cr.StopSequence
				}
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
				applyGenerateTruncation(&res, cr, messagesDropped, originalPromptTokens)
				applyGgmlNumCtxResponse(&res, ggmlCtx)
				rememberMLXPromptChain(m, req.Options, prompt, generateChainMessages, promptTokens, r.Tokenize, r.Detokenize)
				recordInferenceCompletionDetails(c, res.DoneReason, cr.PromptEvalCount, cr.EvalCount, cr.PromptEvalCachedCount, cr.PromptEvalCachedHost, cr.PromptEvalCachedStorage, cr.PromptEvalCachedStorageBackend)
				stopKind := cr.StopKind
				if stopKind == "" {
					stopKind = inferenceStopKind(res.DoneReason, cr.FinishDetails, cr.StopSequence)
				}
				recordInferenceStopKind(c, stopKind, cr.StopSequence, cr.FinishDetails)
				if cr.OriginalPromptTokens > 0 {
					recordInferencePromptSize(c, cr.PromptEvalCount, cr.OriginalPromptTokens, messagesDropped)
				}
				applyEmptyGenClassifyGenerate(&res, opts.NumPredict, !checkpointLoaded.IsZero())

				if !req.Raw {
					if len(cr.Tokens) > 0 {
						// F0686: sampled ids from mlxrunner (weight-parity oracle).
						res.Context = append([]int(nil), cr.Tokens...)
					} else {
						tokens, err := r.Tokenize(c.Request.Context(), prompt+sb.String())
						if err != nil {
							finishGenerateWithError(c, ch, req.Model, &sentDone, err.Error(), 0,
								errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero()))
							return
						}
						res.Context = tokens
					}
				}
			}

			if builtinParser != nil {
				// only send messages with meaningful content (empty messages confuse clients)
				if res.Response != "" || res.Thinking != "" || res.Done || len(res.ToolCalls) > 0 {
					if !deliverStreamChunk(ctx, ch, res) {
						return
					}
					if res.Done {
						sentDone = true
					}
				}

				return
			}

			if !deliverStreamChunk(ctx, ch, res) {
				return
			}
			if res.Done {
				sentDone = true
			}
		}); err != nil {
			if parserErr == nil {
				if isContextCanceled(err) && s.maybeEnqueueGeneratePreempted(
					c.Request.Context(), ch, m, req.Options, req.Model, sb.String(), &sentDone,
					checkpointStart, checkpointLoaded, ggmlCtx,
				) {
					return
				}
				var serr api.StatusError
				extra := errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero())
				if errors.As(err, &serr) {
					finishGenerateWithError(c, ch, req.Model, &sentDone, serr.ErrorMessage, serr.StatusCode, extra)
				} else {
					finishGenerateWithError(c, ch, req.Model, &sentDone, err.Error(), 0, extra)
				}
			}
		}
		if parserErr != nil {
			finishGenerateWithError(c, ch, req.Model, &sentDone, parserErr.Error(), http.StatusInternalServerError,
				errorExtraFromCheckpoints(checkpointStart, checkpointLoaded, firstTokenAt, !firstTokenAt.IsZero()))
		}
	}()

	if req.Stream != nil && !*req.Stream {
		var r api.GenerateResponse
		var allLogprobs []api.Logprob
		var sbThinking strings.Builder
		var sbContent strings.Builder
		for rr := range ch {
			switch t := rr.(type) {
			case api.GenerateResponse:
				sbThinking.WriteString(t.Thinking)
				sbContent.WriteString(t.Response)
				r = t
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

		r.Thinking = sanitizeAssistantThinking(sbThinking.String())
		r.Response = applyLoopTrim(sanitizeAssistantContent(sbContent.String()), r.FinishDetails)
		r.Logprobs = allLogprobs

		c.JSON(http.StatusOK, r)
		return
	}

	if streamKeepalive == nil {
		streamResponse(c, ch)
	}
}
