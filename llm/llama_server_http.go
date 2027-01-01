// HTTP inference, prompt, audio, embedding, and tokenize methods for llamaServerRunner
// (split from llm/llama_server.go, R6).
package llm

import (
	"bufio"
	"bytes"
	"container/list"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"log/slog"
	"math/rand"
	"mime/multipart"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"golang.org/x/image/webp"

	"github.com/ollama/ollama/api"
)

// TranscribeAudio posts one audio file to this llama-server's OpenAI
// transcription route. llama-server accepts response_format=json only and
// returns {"type":"transcript.text.done","text":"..."}. stream returns that
// route's text/event-stream body; the caller closes it to release the slot.
func (s *llamaServerRunner) TranscribeAudio(ctx context.Context, audio []byte, filename, language, prompt, temperature, maxTokens string, stream bool) (string, io.ReadCloser, error) {
	if s == nil || s.port <= 0 {
		return "", nil, errors.New("llama-server ASR has no port")
	}
	if len(audio) == 0 {
		return "", nil, errors.New("audio file is empty")
	}
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return "", nil, err
	}
	var once sync.Once
	release := func() { once.Do(func() { s.sem.Release(1) }) }
	success := false
	defer func() {
		if !success {
			release()
		}
	}()

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return "", nil, err
	}
	if status != ServerStatusReady {
		return "", nil, fmt.Errorf("unexpected server status: %s", status)
	}

	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	name := filepath.Base(filename)
	if name == "" || name == "." || name == string(filepath.Separator) {
		name = "audio.wav"
	}
	part, err := mw.CreateFormFile("file", name)
	if err != nil {
		return "", nil, err
	}
	if _, err := part.Write(audio); err != nil {
		return "", nil, err
	}
	if language != "" {
		if err := mw.WriteField("language", language); err != nil {
			return "", nil, err
		}
	}
	if prompt != "" {
		if err := mw.WriteField("prompt", prompt); err != nil {
			return "", nil, err
		}
	}
	// llama-server rejects every response_format except json.
	if err := mw.WriteField("response_format", "json"); err != nil {
		return "", nil, err
	}
	if stream {
		if err := mw.WriteField("stream", "true"); err != nil {
			return "", nil, err
		}
	}
	// An omitted temperature stays 0 so a transcription stays deterministic.
	if strings.TrimSpace(temperature) == "" {
		temperature = "0"
	}
	if err := mw.WriteField("temperature", temperature); err != nil {
		return "", nil, err
	}
	if strings.TrimSpace(maxTokens) != "" {
		if err := mw.WriteField("max_tokens", strings.TrimSpace(maxTokens)); err != nil {
			return "", nil, err
		}
	}
	if err := mw.Close(); err != nil {
		return "", nil, err
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/v1/audio/transcriptions", s.port)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, &buf)
	if err != nil {
		return "", nil, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	res, err := s.httpClient().Do(req)
	if err != nil {
		return "", nil, fmt.Errorf("llama-server transcription: %w", err)
	}
	if res.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(res.Body, 512))
		res.Body.Close()
		msg := strings.TrimSpace(string(body))
		return "", nil, fmt.Errorf("llama-server transcription: %s", msg)
	}
	contentType := res.Header.Get("Content-Type")
	if stream {
		if contentType == "" {
			contentType = "text/event-stream"
		}
		success = true
		return contentType, &speechAudio{body: res.Body, release: release}, nil
	}
	body, err := io.ReadAll(res.Body)
	res.Body.Close()
	if err != nil {
		return "", nil, err
	}
	success = true
	release()
	return contentType, io.NopCloser(bytes.NewReader(body)), nil
}

// Speak posts text to llama-server POST /tts. response_format is wav or pcm.
// The reader is raw audio. Close it to release the runner slot. stream asks
// llama-server to send chunks as they are synthesized.
func (s *llamaServerRunner) Speak(ctx context.Context, text, voice, format, lang string, speakerRef []byte, stream bool, seed *int64, maxPredict *int, sample SpeechSample) (string, io.ReadCloser, error) {
	if s == nil || s.port <= 0 {
		return "", nil, errors.New("llama-server speech has no port")
	}
	text = strings.TrimSpace(text)
	if text == "" {
		return "", nil, errors.New("speech input is empty")
	}
	if format != "pcm" {
		format = "wav"
	}
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return "", nil, err
	}
	var once sync.Once
	release := func() { once.Do(func() { s.sem.Release(1) }) }
	success := false
	defer func() {
		if !success {
			release()
		}
	}()

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return "", nil, err
	}
	if status != ServerStatusReady {
		return "", nil, fmt.Errorf("unexpected server status: %s", status)
	}

	payload := map[string]any{
		"input":           text,
		"response_format": format,
		"stream":          stream,
	}
	if len(speakerRef) > 0 {
		payload["speaker_ref_b64"] = base64.StdEncoding.EncodeToString(speakerRef)
	} else if strings.TrimSpace(voice) != "" {
		payload["voice"] = strings.TrimSpace(voice)
	}
	if strings.TrimSpace(lang) != "" {
		payload["lang"] = strings.TrimSpace(lang)
	}
	// llama-server stores the seed as uint32. A negative value is the random
	// default, so it is left unset. maxPredict is n_predict (-1 means no cap).
	if seed != nil && *seed >= 0 {
		payload["seed"] = *seed
	}
	if maxPredict != nil {
		payload["n_predict"] = *maxPredict
	}
	if sample.TopK != nil {
		payload["top_k"] = *sample.TopK
	}
	if sample.TopP != nil {
		payload["top_p"] = *sample.TopP
	}
	if sample.RepeatPenalty != nil {
		payload["repeat_penalty"] = *sample.RepeatPenalty
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return "", nil, err
	}
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/tts", s.port)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return "", nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := s.httpClient().Do(req)
	if err != nil {
		return "", nil, fmt.Errorf("llama-server speech: %w", err)
	}
	if res.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(res.Body, 512))
		res.Body.Close()
		msg := strings.TrimSpace(string(body))
		return "", nil, fmt.Errorf("llama-server speech: %s", msg)
	}
	contentType := res.Header.Get("Content-Type")
	if contentType == "" {
		if format == "pcm" {
			contentType = "audio/pcm"
		} else {
			contentType = "audio/wav"
		}
	}
	success = true
	return contentType, &speechAudio{body: res.Body, release: release}, nil
}

// speechAudio holds the in-flight speech permit until the caller finishes the clip.
type speechAudio struct {
	body    io.ReadCloser
	release func()
	once    sync.Once
}

func (a *speechAudio) Read(p []byte) (int, error) { return a.body.Read(p) }

func (a *speechAudio) Close() error {
	var err error
	a.once.Do(func() {
		err = a.body.Close()
		if a.release != nil {
			a.release()
		}
	})
	return err
}

func (s *llamaServerRunner) llamaServerMediaMarker() string {
	if s.mediaMarker != "" {
		return s.mediaMarker
	}
	return "<__media__>"
}

func newLlamaServerMediaMarker() string {
	var b [16]byte
	if _, err := crand.Read(b[:]); err == nil {
		return fmt.Sprintf("<__ollama_media_%x__>", b)
	}

	return fmt.Sprintf("<__ollama_media_%d_%d__>", time.Now().UnixNano(), rand.Int63())
}

func (s *llamaServerRunner) completionPrompt(prompt, leadingBOS string) string {
	if s.tokenizerAddsBOS() {
		if leadingBOS != "" && strings.HasPrefix(prompt, leadingBOS) {
			return strings.TrimPrefix(prompt, leadingBOS)
		}

		if strings.HasPrefix(prompt, "<bos>") {
			return strings.TrimPrefix(prompt, "<bos>")
		}
	}

	return prompt
}

func (s *llamaServerRunner) tokenizerAddsBOS() bool {
	if s.ggml == nil {
		return false
	}

	kv := s.ggml.KV()

	if kv.String("tokenizer.ggml.pre") == "lfm2" {
		return true
	}

	// llama.cpp forces add_bos on for Gemma4 at load time, even for GGUFs
	// whose tokenizer.ggml.add_bos_token metadata is explicitly false. Some
	// GGUFs omit tokenizer.ggml.pre and are still treated as Gemma4 from
	// tokenizer.ggml.model.
	if kv.String("tokenizer.ggml.pre") == "gemma4" || kv.String("tokenizer.ggml.model") == "gemma4" {
		return true
	}

	return kv.Bool("tokenizer.ggml.add_bos_token")
}

func (s *llamaServerRunner) gemma4SoftTokens(ctx context.Context) (Gemma4SoftTokens, error) {
	imageSlot, err := s.gemma4SlotToken(ctx, gemma4ImagePlaceholder)
	if err != nil {
		return Gemma4SoftTokens{}, err
	}
	videoSlot, err := s.gemma4SlotToken(ctx, gemma4VideoPlaceholder)
	if err != nil {
		return Gemma4SoftTokens{}, err
	}
	audioSlot, err := s.gemma4SlotToken(ctx, gemma4AudioPlaceholder)
	if err != nil {
		return Gemma4SoftTokens{}, err
	}
	return Gemma4SoftTokens{Image: imageSlot, Video: videoSlot, Audio: audioSlot}, nil
}

func (s *llamaServerRunner) gemma4SlotToken(ctx context.Context, placeholder string) (int, error) {
	parseSpecial := true
	toks, err := s.tokenize(ctx, placeholder, false, &parseSpecial)
	if err != nil {
		return 0, fmt.Errorf("tokenize gemma4 placeholder %q: %w", placeholder, err)
	}
	if len(toks) == 0 {
		return 0, fmt.Errorf("gemma4 placeholder %q tokenized to empty ids", placeholder)
	}
	return toks[len(toks)-1], nil
}

func (s *llamaServerRunner) placeholderToken(ctx context.Context, placeholder string) (int, error) {
	parseSpecial := true
	toks, err := s.tokenize(ctx, placeholder, false, &parseSpecial)
	if err != nil {
		return 0, err
	}
	if len(toks) == 0 {
		return 0, nil
	}
	return toks[len(toks)-1], nil
}

func (s *llamaServerRunner) lfm2VisionTokens(ctx context.Context) (Lfm2VisionTokens, error) {
	slots := Lfm2VisionTokens{Image: 396}
	if id, err := s.placeholderToken(ctx, "<image>"); err == nil && id != 0 {
		slots.Image = id
	}
	start, err := s.placeholderToken(ctx, "<|image_start|>")
	if err != nil {
		return Lfm2VisionTokens{}, err
	}
	end, err := s.placeholderToken(ctx, "<|image_end|>")
	if err != nil {
		return Lfm2VisionTokens{}, err
	}
	slots.Start = start
	slots.End = end
	slots.UseBlock = start != 0 && end != 0
	return slots, nil
}

func (s *llamaServerRunner) glmocrVisionTokens(ctx context.Context) (Lfm2VisionTokens, error) {
	slots := Lfm2VisionTokens{Image: 59280, Start: 59256, End: 59257}
	if id, err := s.placeholderToken(ctx, "<|image_start|>"); err == nil && id != 0 {
		slots.Start = id
	}
	if id, err := s.placeholderToken(ctx, "<|image_end|>"); err == nil && id != 0 {
		slots.End = id
	}
	if id, err := s.placeholderToken(ctx, "<|image|>"); err == nil && id != 0 {
		slots.Image = id
	}
	slots.UseBlock = slots.Start != 0 && slots.End != 0
	return slots, nil
}

func (s *llamaServerRunner) mistral3VisionTokens(ctx context.Context) (Mistral3VisionTokens, error) {
	slots := Mistral3VisionTokens{Img: 10, Break: 12, End: 13}
	if id, err := s.placeholderToken(ctx, "[IMG]"); err == nil && id != 0 {
		slots.Img = id
	}
	if id, err := s.placeholderToken(ctx, "[IMG_BREAK]"); err == nil && id != 0 {
		slots.Break = id
	}
	if id, err := s.placeholderToken(ctx, "[IMG_END]"); err == nil && id != 0 {
		slots.End = id
	}
	return slots, nil
}

func (s *llamaServerRunner) deepseekOcrVisionTokens(ctx context.Context) (DeepseekOcrVisionTokens, error) {
	slots := DeepseekOcrVisionTokens{Image: 128815}
	if id, err := s.placeholderToken(ctx, "<image>"); err == nil && id != 0 {
		slots.Image = id
	}
	return slots, nil
}

func (s *llamaServerRunner) paddedInjectDetokenizeFallback(ctx context.Context, tokens []int, media []MediaData, reason string, attrs ...any) (string, error) {
	if len(media) == 0 {
		return "", fmt.Errorf("padded inject layout mismatch")
	}
	args := append([]any{"media", len(media), "prompt_tokens", len(tokens)}, attrs...)
	slog.Warn(reason, args...)
	return s.Detokenize(ctx, tokens)
}

func (s *llamaServerRunner) completionPromptForRequest(ctx context.Context, req CompletionRequest) (prompt any, truncated bool, originalTokens int, err error) {
	media := completionMediaFromRequest(req)
	for _, img := range req.Images {
		if img.HasPrecomputedEmbedding() {
			return nil, false, 0, api.StatusError{
				StatusCode:   http.StatusBadRequest,
				ErrorMessage: "precomputed_embedding is not supported on llama-server (multimodal_data is base64 rasters only); use ggml llamarunner or ollama-engine for Qwen3-VL",
			}
		}
		if img.HasProcessorOutput() {
			return nil, false, 0, api.StatusError{
				StatusCode:   http.StatusBadRequest,
				ErrorMessage: "processor_output is not supported on llama-server (multimodal_data is base64 rasters only); use ollama-engine for Qwen3-VL",
			}
		}
	}

	if len(req.PromptTokens) > 0 {
		tokens := req.PromptTokens
		// WHY truncate with media: pretokenized multimodal layouts can exceed num_ctx;
		// skipping truncate when images were attached left oversized prompts on llama-server.
		// truncateCompletionTokens keeps vision_start…vision_end blocks intact.
		if req.Truncate && s.options.NumCtx > 1 {
			fullPromptLimit := s.options.NumCtx - 1
			if len(tokens) > fullPromptLimit {
				if !s.launch.config.ContextShift {
					return nil, false, 0, api.StatusError{
						StatusCode:   http.StatusBadRequest,
						ErrorMessage: ContextOverflowMessage(len(tokens), s.options.NumCtx),
					}
				}
				nKeep := req.Options.NumKeep
				if nKeep < 0 {
					nKeep = len(tokens)
				}
				if s.tokenizerAddsBOS() {
					nKeep++
				}
				nKeep = min(nKeep, fullPromptLimit)
				limit := contextShiftPromptLimit(s.options.NumCtx, nKeep)
				tokens, truncated, originalTokens = truncateCompletionTokens(tokens, limit, nKeep)
				if truncated {
					slog.Warn("truncating pretokenized prompt", "limit", limit, "prompt", originalTokens, "keep", nKeep, "new", len(tokens), "media", len(media))
				}
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeQwen3VLHFRunner {
			if qwen3VLPromptHasVisionBlocks(tokens) {
				promptStr, mediaCount, err := buildLlamaServerPaddedMultimodalPrompt(ctx, s.Detokenize, tokens, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				// WHY detokenize fallback: client sent rasters but pretokenized ids lack
				// vision_start — token-only path would drop multimodal_data entirely.
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids runner_inject without vision blocks; using detokenized prompt + media markers")
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeGemma4ImgRunner {
			slots, err := s.gemma4SoftTokens(ctx)
			if err != nil {
				return nil, false, 0, err
			}
			if gemma4PromptHasSoftSlots(tokens, slots) {
				promptStr, mediaCount, err := buildLlamaServerGemma4PaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slots, req.Gemma4PaddedMedia, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids gemma4 inject without multimodal soft tokens; using detokenized prompt + media markers",
					"image_slot", slots.Image, "video_slot", slots.Video, "audio_slot", slots.Audio)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeMllamaImgRunner {
			slot := mllamaImageSlotTokenDefault
			if id, err := s.placeholderToken(ctx, "<|image|>"); err == nil && id != 0 {
				slot = id
			}
			if promptHasSlotToken(tokens, slot) {
				promptStr, mediaCount, err := buildLlamaServerSlotPaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slot, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids mllama inject without image slot; using detokenized prompt + media markers",
					"image_slot", slot)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeGemma3ImgRunner {
			slot := gemma3ImageSlotTokenDefault
			if id, err := s.placeholderToken(ctx, "<start_of_image>"); err == nil && id != 0 {
				slot = id
			}
			if promptHasSlotToken(tokens, slot) {
				promptStr, mediaCount, err := buildLlamaServerSlotPaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slot, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids gemma3 inject without start_of_image slot; using detokenized prompt + media markers",
					"image_slot", slot)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeLlama4ImgRunner {
			if llama4PromptHasVisionBlocks(tokens) {
				promptStr, mediaCount, err := buildLlamaServerLlama4PaddedMultimodalPrompt(ctx, s.Detokenize, tokens, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids llama4 inject without image blocks; using detokenized prompt + media markers")
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeLfm2ImgRunner || req.PaddedLayoutConsume == PaddedLayoutConsumeGlmocrImgRunner {
			var slots Lfm2VisionTokens
			var err error
			if req.PaddedLayoutConsume == PaddedLayoutConsumeGlmocrImgRunner {
				slots, err = s.glmocrVisionTokens(ctx)
			} else {
				slots, err = s.lfm2VisionTokens(ctx)
			}
			if err != nil {
				return nil, false, 0, err
			}
			if lfm2PromptHasVisionSlots(tokens, slots) {
				promptStr, mediaCount, err := buildLlamaServerLfm2PaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slots, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids lfm2/glmocr inject without vision slots; using detokenized prompt + media markers",
					"use_block", slots.UseBlock, "image", slots.Image, "start", slots.Start, "end", slots.End)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeMistral3ImgRunner {
			slots, err := s.mistral3VisionTokens(ctx)
			if err != nil {
				return nil, false, 0, err
			}
			if mistral3PromptHasVisionBlocks(tokens, slots) {
				promptStr, mediaCount, err := buildLlamaServerMistral3PaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slots, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids mistral3 inject without IMG blocks; using detokenized prompt + media markers",
					"img", slots.Img, "end", slots.End)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		if req.PaddedLayoutConsume == PaddedLayoutConsumeDeepseekOcrImgRunner {
			slots, err := s.deepseekOcrVisionTokens(ctx)
			if err != nil {
				return nil, false, 0, err
			}
			if deepseekOcrPromptHasImageRuns(tokens, slots.Image) {
				promptStr, mediaCount, err := buildLlamaServerDeepseekOcrPaddedMultimodalPrompt(ctx, s.Detokenize, tokens, slots.Image, s.llamaServerMediaMarker())
				if err != nil {
					return nil, false, 0, err
				}
				return llamaServerPaddedInjectPrompt{PromptString: promptStr, MediaCount: mediaCount}, truncated, originalTokens, nil
			}
			if len(media) > 0 {
				promptStr, err := s.paddedInjectDetokenizeFallback(ctx, tokens, media,
					"padded_input_ids deepseekocr inject without image runs; using detokenized prompt + media markers",
					"image", slots.Image)
				if err != nil {
					return nil, false, 0, err
				}
				return promptStr, truncated, originalTokens, nil
			}
		}

		return tokens, truncated, originalTokens, nil
	}

	promptVal := s.completionPrompt(req.Prompt, req.LeadingBOS)
	if !req.Truncate || len(media) > 0 || s.options.NumCtx <= 1 || len(promptVal) < s.options.NumCtx {
		return promptVal, false, 0, nil
	}

	tokens, err := s.tokenize(ctx, promptVal, true, nil)
	if err != nil {
		return nil, false, 0, err
	}

	// llama-server rejects prompts that fill the entire slot context, while the
	// old runner could accept exactly num_ctx prompt tokens. Keep one token of
	// headroom so token-level truncation preserves old behavior as closely as
	// llama-server allows.
	fullPromptLimit := s.options.NumCtx - 1
	if len(tokens) <= fullPromptLimit {
		return promptVal, false, 0, nil
	}

	if !s.launch.config.ContextShift {
		return nil, false, 0, api.StatusError{
			StatusCode:   http.StatusBadRequest,
			ErrorMessage: ContextOverflowMessage(len(tokens), s.options.NumCtx),
		}
	}

	nKeep := req.Options.NumKeep
	if nKeep < 0 {
		nKeep = len(tokens)
	}
	if s.tokenizerAddsBOS() {
		nKeep++
	}
	nKeep = min(nKeep, fullPromptLimit)

	limit := contextShiftPromptLimit(s.options.NumCtx, nKeep)
	discard := len(tokens) - limit
	truncatedTokens := make([]int, 0, limit)
	truncatedTokens = append(truncatedTokens, tokens[:nKeep]...)
	truncatedTokens = append(truncatedTokens, tokens[nKeep+discard:]...)

	slog.Warn("truncating input prompt", "limit", limit, "prompt", len(tokens), "keep", nKeep, "new", len(truncatedTokens))
	return truncatedTokens, true, len(tokens), nil
}

func contextShiftPromptLimit(numCtx, numKeep int) int {
	if numCtx <= 1 {
		return 0
	}

	numKeep = max(0, min(numKeep, numCtx-1))

	// Match the old runners' first context shift: preserve num_keep, then free
	// roughly half of the remaining context before generation needs the slot.
	return numCtx - max((numCtx-numKeep)/2, 1)
}

func (s *llamaServerRunner) ContextLength() int {
	return s.options.NumCtx
}

// GrowNumCtx asks llama-server to enlarge KV in place (POST /kv/grow).
// Fail → caller reloads.
func (s *llamaServerRunner) GrowNumCtx(ctx context.Context, n int) error {
	if n <= 0 {
		return fmt.Errorf("GrowNumCtx: n_ctx must be > 0")
	}
	if n <= s.options.NumCtx {
		return nil
	}
	body, err := json.Marshal(map[string]int{"n_ctx": n})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		fmt.Sprintf("http://127.0.0.1:%d/kv/grow", s.port), bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.httpClient().Do(req)
	if err != nil {
		return fmt.Errorf("kv grow: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("kv grow read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("kv grow HTTP %d: %s", resp.StatusCode, s.statusErrorMessage(raw))
	}
	var out struct {
		OK       bool `json:"ok"`
		NCtx     int  `json:"n_ctx"`
		NCtxSeq  int  `json:"n_ctx_seq"`
		NCtxFrom int  `json:"n_ctx_from"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return fmt.Errorf("kv grow unmarshal: %w", err)
	}
	if out.NCtxSeq > 0 {
		s.options.NumCtx = out.NCtxSeq
	} else {
		s.options.NumCtx = n
	}
	slog.Info("in-place kv grow", "from", out.NCtxFrom, "n_ctx_seq", s.options.NumCtx, "n_ctx", out.NCtx)
	return nil
}

// ShrinkNumCtx packs live KV then cuts the buffer (POST /kv/shrink).
// Fails if live tokens do not fit. Not used automatically on smaller num_ctx.
func (s *llamaServerRunner) ShrinkNumCtx(ctx context.Context, n int) error {
	if n <= 0 {
		return fmt.Errorf("ShrinkNumCtx: n_ctx must be > 0")
	}
	if n >= s.options.NumCtx {
		return nil
	}
	body, err := json.Marshal(map[string]int{"n_ctx": n})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		fmt.Sprintf("http://127.0.0.1:%d/kv/shrink", s.port), bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.httpClient().Do(req)
	if err != nil {
		return fmt.Errorf("kv shrink: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("kv shrink read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("kv shrink HTTP %d: %s", resp.StatusCode, s.statusErrorMessage(raw))
	}
	var out struct {
		OK       bool `json:"ok"`
		NCtx     int  `json:"n_ctx"`
		NCtxSeq  int  `json:"n_ctx_seq"`
		NCtxFrom int  `json:"n_ctx_from"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return fmt.Errorf("kv shrink unmarshal: %w", err)
	}
	if out.NCtxSeq > 0 {
		s.options.NumCtx = out.NCtxSeq
	} else {
		s.options.NumCtx = n
	}
	slog.Info("in-place kv shrink", "from", out.NCtxFrom, "n_ctx_seq", s.options.NumCtx, "n_ctx", out.NCtx)
	return nil
}

// llamaServerCompletionRequest is the request format for llama-server's POST /completion endpoint.
//
// WHY NPredict is omitempty: a normal completion leaves the length to the server.
// Prefill must send 0, so it posts a raw map instead of this struct.
type llamaServerCompletionRequest struct {
	Prompt          any             `json:"prompt"`
	Stream          bool            `json:"stream"`
	CachePrompt     bool            `json:"cache_prompt"`
	NPredict        int             `json:"n_predict,omitempty"`
	NKeep           int             `json:"n_keep,omitempty"`
	Temperature     float32         `json:"temperature"`
	TopK            int             `json:"top_k"`
	TopP            float32         `json:"top_p"`
	MinP            float32         `json:"min_p"`
	Stop            []string        `json:"stop,omitempty"`
	RepeatPenalty   float32         `json:"repeat_penalty"`
	RepeatLastN     int             `json:"repeat_last_n"`
	FreqPenalty     float32         `json:"frequency_penalty"`
	PresPenalty     float32         `json:"presence_penalty"`
	TypicalP        float32         `json:"typical_p,omitempty"`
	Seed            int             `json:"seed"`
	Grammar         string          `json:"grammar,omitempty"`
	JsonSchema      json.RawMessage `json:"json_schema,omitempty"`
	NProbs          int             `json:"n_probs,omitempty"`
	IDSlot          int             `json:"id_slot,omitempty"`
	PreservedTokens       []string                   `json:"preserved_tokens,omitempty"`
	LogitBias             [][]float64                `json:"logit_bias,omitempty"`
	NeuronResiduals       map[int][]float32          `json:"neuron_residuals,omitempty"`
	NeuronExpertResiduals map[int]map[int][]float32  `json:"neuron_expert_residuals,omitempty"`
	NeuronMulDense        map[int][]float32          `json:"neuron_mul_dense,omitempty"`
	NeuronMulMoE          map[int][]NeuronMulMoESlot `json:"neuron_mul_moe,omitempty"`
	NeuronSteerHash       uint64                     `json:"neuron_steer_hash,omitempty"`
}

// schemaGrammars caches the grammars llama-server derives from JSON schemas,
// most recently used first. The conversion depends only on the llama-server
// build, which is fixed for the process, so entries are shared by every
// runner and never expire.
var schemaGrammars = struct {
	sync.Mutex
	entries map[string]*list.Element
	order   list.List
}{entries: map[string]*list.Element{}}

const schemaGrammarsSize = 64

type schemaGrammar struct {
	schema, grammar string
}

// schemaGrammar converts a JSON schema to GBNF with llama-server's own
// converter. An empty completion evaluates and generates nothing, but its
// final response still reports the grammar the schema was converted to.
func (s *llamaServerRunner) schemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	key := string(schema)
	schemaGrammars.Lock()
	if e, ok := schemaGrammars.entries[key]; ok {
		schemaGrammars.order.MoveToFront(e)
		schemaGrammars.Unlock()
		return e.Value.(*schemaGrammar).grammar, nil
	}
	schemaGrammars.Unlock()

	body, err := json.Marshal(struct {
		Prompt         [][]int         `json:"prompt"`
		NPredict       int             `json:"n_predict"`
		JsonSchema     json.RawMessage `json:"json_schema"`
		ResponseFields []string        `json:"response_fields"`
	}{Prompt: [][]int{{}}, JsonSchema: schema, ResponseFields: []string{"generation_settings/grammar"}})
	if err != nil {
		return "", fmt.Errorf("failed to marshal grammar request: %v", err)
	}
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating grammar request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")
	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		return "", fmt.Errorf("llama-server grammar request failed: %v", err)
	}
	defer res.Body.Close()
	resBody, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server grammar response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(resBody)}
	}
	var lsRes struct {
		Grammar string `json:"generation_settings/grammar"`
	}
	if err := json.Unmarshal(resBody, &lsRes); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server grammar response: %v", err)
	}
	if lsRes.Grammar == "" {
		return "", errors.New("llama-server returned no grammar for the schema")
	}

	schemaGrammars.Lock()
	defer schemaGrammars.Unlock()
	if _, ok := schemaGrammars.entries[key]; !ok {
		if schemaGrammars.order.Len() == schemaGrammarsSize {
			oldest := schemaGrammars.order.Back()
			delete(schemaGrammars.entries, oldest.Value.(*schemaGrammar).schema)
			schemaGrammars.order.Remove(oldest)
		}
		schemaGrammars.entries[key] = schemaGrammars.order.PushFront(&schemaGrammar{schema: key, grammar: lsRes.Grammar})
	}
	return lsRes.Grammar, nil
}

func llamaServerPreservedTokens(parserTokens []string, toolCallTag string) []string {
	tokens := append([]string{}, parserTokens...)
	tokens = append(tokens, llamaServerPreservedTokensForToolTag(toolCallTag)...)
	return tokens
}

// llama-server only preserves strings that tokenize to one special token. Some
// Go templates use a parser tag like "[TOOL_CALLS][", where the first segment
// is the special token and the trailing "[" is regular JSON punctuation.
func llamaServerPreservedTokensForToolTag(tag string) []string {
	if tag == "" || tag == "{" || tag == "[" {
		return nil
	}

	if token := leadingSpecialTokenCandidate(tag); token != "" {
		return []string{token}
	}

	return []string{tag}
}

func leadingSpecialTokenCandidate(tag string) string {
	if len(tag) == 0 {
		return ""
	}

	var close byte
	switch tag[0] {
	case '[':
		close = ']'
	case '<':
		close = '>'
	default:
		return ""
	}

	end := strings.IndexByte(tag, close)
	if end <= 0 {
		return ""
	}

	return tag[:end+1]
}

// llamaServerMultimodalPrompt is used when images are present.
// llama-server's /completion endpoint accepts this as the "prompt" field.
type llamaServerMultimodalPrompt struct {
	PromptString   string   `json:"prompt_string"`
	MultimodalData []string `json:"multimodal_data"`
}

// llamaServerCompletionResponse is the response format from llama-server's /completion endpoint.
type llamaServerCompletionResponse struct {
	Content                 string                 `json:"content"`
	Stop                    bool                   `json:"stop"`
	StopType                string                 `json:"stop_type"`
	StoppingWord            string                 `json:"stopping_word"`
	Timings                 llamaServerTimings     `json:"timings"`
	CompletionProbabilities []llamaServerTokenProb `json:"completion_probabilities"`
}

type llamaServerChatChoice struct {
	Delta struct {
		Content          string `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
		ToolCalls        []struct {
			Index    int    `json:"index"`
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
	Logprobs     struct {
		Content []llamaServerTokenProb `json:"content"`
	} `json:"logprobs"`
}

type llamaServerChatResponse struct {
	Choices []llamaServerChatChoice `json:"choices"`
	Timings llamaServerTimings      `json:"timings"`
	Error   any                     `json:"error"`
}

type llamaServerTimings struct {
	CacheN    int     `json:"cache_n"`
	PromptN   int     `json:"prompt_n"`
	PromptMS  float64 `json:"prompt_ms"`
	PredictN  int     `json:"predicted_n"`
	PredictMS float64 `json:"predicted_ms"`
}

func (t llamaServerTimings) promptEvalCount() int {
	return t.CacheN + t.PromptN
}

type llamaServerApplyTemplateResponse struct {
	Prompt string `json:"prompt"`
	Error  any    `json:"error"`
}

type llamaServerTokenProb struct {
	ID          int                    `json:"id"`
	Token       string                 `json:"token"`
	Logprob     float64                `json:"logprob"`
	Prob        float64                `json:"prob"`
	TopLogprobs []llamaServerTokenProb `json:"top_logprobs"`
	TopProbs    []llamaServerTokenProb `json:"top_probs"`
}

func (s *llamaServerRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	req.Media = completionMediaFromRequest(req)
	numComputed := llamaSessionPrefixTracker.estimate(s.modelPath, req.PromptCacheKey, req.PromptTokens, req.CacheReset)
	stripCoveredCompletionMedia(&req, numComputed, s.visionSpanHints(ctx, req))
	if numComputed > 0 && len(req.PromptTokens) > 0 {
		slog.Debug("llama-server strip covered mm payload",
			"num_computed", numComputed,
			"prompt_cache_key", req.PromptCacheKey,
			"media", len(req.Media),
		)
	}
	slog.Debug("llama-server completion request", "media", len(req.Media), "prompt_len", len(req.Prompt), "prompt_tokens", len(req.PromptTokens), "padded_layout_consume", req.PaddedLayoutConsume)

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}
	if err := attachNeuronResiduals(&req, s.modelPath); err != nil {
		return err
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	prompt, promptTruncated, originalPromptTokens, err := s.completionPromptForRequest(ctx, req)
	if err != nil {
		return err
	}

	// Build the llama-server request
	lsReq := llamaServerCompletionRequest{
		Prompt:          prompt,
		Stream:          true,
		CachePrompt:     llamaServerCachePrompt(req.CacheReset),
		NPredict:        req.Options.NumPredict,
		NKeep:           req.Options.NumKeep,
		Temperature:     req.Options.Temperature,
		TopK:            req.Options.TopK,
		TopP:            req.Options.TopP,
		MinP:            req.Options.MinP,
		Stop:            req.Options.Stop,
		RepeatPenalty:   req.Options.RepeatPenalty,
		RepeatLastN:     req.Options.RepeatLastN,
		FreqPenalty:     req.Options.FrequencyPenalty,
		PresPenalty:     req.Options.PresencePenalty,
		TypicalP:        req.Options.TypicalP,
		Seed:                  req.Options.Seed,
		PreservedTokens:       llamaServerPreservedTokens(req.PreservedTokens, req.ToolCallTag),
		NeuronResiduals:       req.NeuronResiduals,
		NeuronExpertResiduals: req.NeuronExpertResiduals,
		NeuronMulDense:        req.NeuronMulDense,
		NeuronMulMoE:          req.NeuronMulMoE,
		NeuronSteerHash:       req.NeuronSteerHash,
	}
	if len(req.Options.LogitBias) > 0 {
		lsReq.LogitBias = make([][]float64, 0, len(req.Options.LogitBias))
		for id, bias := range req.Options.LogitBias {
			lsReq.LogitBias = append(lsReq.LogitBias, []float64{float64(id), float64(bias)})
		}
	}

	if req.Logprobs {
		lsReq.NProbs = max(req.TopLogprobs, 1)
	}

	// Handle format: pass JSON schema directly to llama-server, or use grammar.
	// M15f: also accept {"type":"gbnf","grammar":"..."}.
	if len(req.Format) > 0 {
		switch string(req.Format) {
		case `null`, `""`:
			// not set
		case `"json"`:
			lsReq.Grammar = grammarJSON
		default:
			if req.Format[0] == '{' {
				var probe struct {
					Type    string `json:"type"`
					Grammar string `json:"grammar"`
				}
				if err := json.Unmarshal(req.Format, &probe); err == nil &&
					strings.EqualFold(strings.TrimSpace(probe.Type), "gbnf") {
					if strings.TrimSpace(probe.Grammar) == "" {
						return fmt.Errorf("gbnf format requires non-empty grammar")
					}
					lsReq.Grammar = probe.Grammar
				} else {
					lsReq.JsonSchema = req.Format
				}
			} else {
				return fmt.Errorf("invalid format: %q; expected \"json\", a JSON Schema object, or {\"type\":\"gbnf\",\"grammar\":\"...\"}", req.Format)
			}
		}
	} else if req.Grammar != "" {
		lsReq.Grammar = req.Grammar
	}

	// A format on a thinking response applies after the closing string, which
	// only a grammar of our own can express, so a schema is converted first.
	if len(req.ThinkingClose) > 0 && (lsReq.Grammar != "" || lsReq.JsonSchema != nil) {
		if lsReq.Grammar == "" {
			grammar, err := s.schemaGrammar(ctx, lsReq.JsonSchema)
			if err != nil {
				return err
			}
			lsReq.Grammar, lsReq.JsonSchema = grammar, nil
		}
		lsReq.Grammar = thinkingGrammar(req.ThinkingClose, lsReq.Grammar)
	}

	// Convert media: padded inject uses pretokenized vision blocks; otherwise
	// replace Ollama's stable [img-N] markers with the per-process llama-server marker.
	switch p := lsReq.Prompt.(type) {
	case llamaServerPaddedInjectPrompt:
		mediaData, err := paddedInjectMediaPayloads(req.Media, p.MediaCount)
		if err != nil {
			return err
		}
		lsReq.Prompt = llamaServerMultimodalPrompt{
			PromptString:   p.PromptString,
			MultimodalData: mediaData,
		}
		slog.Info("padded_input_ids llama-server inject",
			"prompt_tokens", len(req.PromptTokens),
			"media", p.MediaCount,
			"prompt_string_len", len(p.PromptString),
		)
	case string:
		if len(req.Media) > 0 {
			promptStr := p
			var mediaData []string
			for _, media := range req.Media {
				marker := fmt.Sprintf("[img-%d]", media.ID)
				promptStr = strings.Replace(promptStr, marker, s.llamaServerMediaMarker(), 1)
				data, err := llamaServerMediaBytes(media.Data)
				if err != nil {
					return err
				}
				mediaData = append(mediaData, base64.StdEncoding.EncodeToString(data))
			}
			lsReq.Prompt = llamaServerMultimodalPrompt{
				PromptString:   promptStr,
				MultimodalData: mediaData,
			}
		}
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal completion request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating completion request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server completion error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	// Parse SSE stream from llama-server. Delay the final Done callback until
	// after the response body is closed because routes may tokenize from that
	// callback to build the final Generate context.
	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	var lastToken string
	var tokenRepeat int
	var finalResp CompletionResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}

			var lsResp llamaServerCompletionResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server response: %v", err)
			}

			// Token repeat detection
			switch {
			case strings.TrimSpace(lsResp.Content) == lastToken:
				tokenRepeat++
			default:
				lastToken = strings.TrimSpace(lsResp.Content)
				tokenRepeat = 0
			}
			if tokenRepeat > 100 {
				slog.Debug("prediction aborted, token repeat limit reached")
				return fmt.Errorf("prediction aborted, token repeat limit reached")
			}

			if lsResp.Content != "" && !lsResp.Stop {
				resp := CompletionResponse{
					Content: lsResp.Content,
				}
				resp.Logprobs = convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0)
				fn(resp)
			}

			if lsResp.Stop {
				doneReason := DoneReasonStop
				if lsResp.StopType == "limit" {
					doneReason = DoneReasonLength
				}

				finalResp = CompletionResponse{
					Content:               lsResp.Content,
					Done:                  true,
					DoneReason:            doneReason,
					StopSequence:          lsResp.StoppingWord,
					PromptEvalCount:       lsResp.Timings.promptEvalCount(),
					PromptEvalCachedCount: lsResp.Timings.CacheN,
					PromptEvalDuration:    time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond)),
					EvalCount:             lsResp.Timings.PredictN,
					EvalDuration:          time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond)),
					PromptTruncated:       promptTruncated,
					OriginalPromptTokens:  originalPromptTokens,
				}
				hasFinalResp = true
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		llamaSessionPrefixTracker.record(s.modelPath, req.PromptCacheKey, req.PromptTokens, req.CacheReset)
		return deliverFinalLlamaServerStream(ctx, scanner, res.Body, func() { fn(finalResp) }, "response")
	}

	if err := scanner.Err(); err != nil {
		if err := llamaServerStreamLimitError("response", err); err != nil {
			return err
		}
		if isBenignLlamaServerStreamError(ctx, err) {
			return ctx.Err()
		}
		if strings.Contains(err.Error(), "unexpected EOF") || strings.Contains(err.Error(), "forcibly closed") {
			s.Close()
			msg := s.lastErrMsg()
			if msg == "" {
				msg = err.Error()
			}
			return fmt.Errorf("an error was encountered while running the model: %s", msg)
		}
		return fmt.Errorf("error reading llama-server response: %v", err)
	}

	return nil
}

func deliverFinalLlamaServerStream(ctx context.Context, scanner *bufio.Scanner, body io.Closer, deliver func(), label string) error {
	for scanner.Scan() {
	}
	drainErr := scanner.Err()
	if err := body.Close(); err != nil && drainErr == nil && !isBenignLlamaServerStreamError(ctx, err) {
		return fmt.Errorf("error closing llama-server %s: %v", label, err)
	}
	deliver()
	if drainErr != nil {
		if err := llamaServerStreamLimitError(label, drainErr); err != nil {
			return err
		}
		if isBenignLlamaServerStreamError(ctx, drainErr) {
			return nil
		}
		return fmt.Errorf("error reading llama-server %s: %v", label, drainErr)
	}
	return nil
}

func isBenignLlamaServerStreamError(ctx context.Context, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "context canceled") || strings.Contains(msg, "operation was canceled")
}

func llamaServerStreamLimitError(label string, err error) error {
	if !strings.Contains(err.Error(), "token too long") {
		return nil
	}

	return fmt.Errorf("llama-server %s stream event exceeded %d MB limit", label, llamaServerStreamMaxBufferSize/(1000*1000))
}

func (s *llamaServerRunner) statusErrorMessage(body []byte) string {
	errMsg := strings.TrimSpace(string(body))
	statusMsg := s.lastErrMsg()
	if statusMsg == "" {
		return errMsg
	}

	if IsOutOfMemoryMessage(statusMsg) && !strings.Contains(strings.ToLower(errMsg), strings.ToLower(statusMsg)) {
		return strings.TrimSpace(errMsg + "\n" + statusMsg)
	}

	return errMsg
}

// convertLogprobs converts llama-server's completion_probabilities to Ollama's Logprob format.
// includeTop controls whether top alternatives are included in the output.
func convertLogprobs(probs []llamaServerTokenProb, includeTop bool) []Logprob {
	if len(probs) == 0 {
		return nil
	}
	result := make([]Logprob, len(probs))
	for i, p := range probs {
		// llama-server uses "logprob" for log-probs mode, "prob" for sampling-probs mode
		logprob := p.Logprob
		if logprob == 0 && p.Prob != 0 {
			logprob = p.Prob // Use whichever is set
		}
		result[i] = Logprob{
			TokenLogprob: TokenLogprob{
				Token:   p.Token,
				Logprob: logprob,
				ID:      IntPtr(p.ID),
			},
		}

		if !includeTop {
			continue
		}

		// Convert top logprobs (could be top_logprobs or top_probs depending on mode)
		topProbs := p.TopLogprobs
		if len(topProbs) == 0 {
			topProbs = p.TopProbs
		}
		for _, tp := range topProbs {
			tl := tp.Logprob
			if tl == 0 && tp.Prob != 0 {
				tl = tp.Prob
			}
			result[i].TopLogprobs = append(result[i].TopLogprobs, TokenLogprob{
				Token:   tp.Token,
				Logprob: tl,
				ID:      IntPtr(tp.ID),
			})
		}
	}
	return result
}

func (s *llamaServerRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	data, err := s.llamaServerChatRequest(req, false)
	if err != nil {
		return "", err
	}

	body, err := json.Marshal(data)
	if err != nil {
		return "", fmt.Errorf("failed to marshal chat template request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/apply-template", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating chat template request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return "", err
		}
		return "", fmt.Errorf("llama-server apply-template error: %w", err)
	}
	defer res.Body.Close()

	bodyBytes, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server template response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	var lsResp llamaServerApplyTemplateResponse
	if err := json.Unmarshal(bodyBytes, &lsResp); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server template response: %v", err)
	}
	if lsResp.Error != nil {
		return "", fmt.Errorf("llama-server template error: %v", lsResp.Error)
	}

	return lsResp.Prompt, nil
}

func (s *llamaServerRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	slog.Debug("llama-server chat request", "messages", len(req.Messages), "tools", len(req.Tools))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}
	var steerReq CompletionRequest
	steerReq.Options = req.Options
	if err := attachNeuronResiduals(&steerReq, s.modelPath); err != nil {
		return err
	}

	if err := s.sem.Acquire(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting chat request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	lsReq, err := s.llamaServerChatRequest(req, true)
	if err != nil {
		return err
	}
	attachNeuronResidualsToMap(lsReq, steerReq)

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal chat request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating chat request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server chat error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	toolCalls := map[int]*llamaServerToolCallAccumulator{}
	var finalResp ChatResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				continue
			}

			var lsResp llamaServerChatResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server chat response: %v", err)
			}
			if lsResp.Error != nil {
				return fmt.Errorf("llama-server chat error: %v", lsResp.Error)
			}
			if len(lsResp.Choices) == 0 {
				continue
			}

			choice := lsResp.Choices[0]
			resp := ChatResponse{
				Message: api.Message{
					Role:     "assistant",
					Content:  choice.Delta.Content,
					Thinking: choice.Delta.ReasoningContent,
				},
				Logprobs: convertLogprobs(choice.Logprobs.Content, req.TopLogprobs > 0),
			}

			for _, tc := range choice.Delta.ToolCalls {
				acc := toolCalls[tc.Index]
				if acc == nil {
					acc = &llamaServerToolCallAccumulator{index: tc.Index}
					toolCalls[tc.Index] = acc
				}
				acc.id += tc.ID
				if tc.Function.Name != "" {
					acc.name += tc.Function.Name
				}
				acc.arguments += tc.Function.Arguments
			}

			if choice.FinishReason != nil {
				doneReason := DoneReasonStop
				if *choice.FinishReason == "length" {
					doneReason = DoneReasonLength
				}

				resp.Done = true
				resp.DoneReason = doneReason
				resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
				resp.PromptEvalCachedCount = lsResp.Timings.CacheN
				resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
				resp.EvalCount = lsResp.Timings.PredictN
				resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				toolCalls, err := accumulatedToolCalls(toolCalls)
				if err != nil {
					return err
				}
				resp.Message.ToolCalls = toolCalls
				finalResp = resp
				hasFinalResp = true
				break
			}

			if resp.Message.Content != "" || resp.Message.Thinking != "" || len(resp.Logprobs) > 0 {
				fn(resp)
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		return deliverFinalLlamaServerStream(ctx, scanner, res.Body, func() { fn(finalResp) }, "chat response")
	}

	if err := scanner.Err(); err != nil {
		if err := llamaServerStreamLimitError("chat response", err); err != nil {
			return err
		}
		if isBenignLlamaServerStreamError(ctx, err) {
			return ctx.Err()
		}
		if strings.Contains(err.Error(), "unexpected EOF") || strings.Contains(err.Error(), "forcibly closed") {
			s.Close()
			msg := s.lastErrMsg()
			if msg == "" {
				msg = err.Error()
			}
			return fmt.Errorf("an error was encountered while running the model: %s", msg)
		}
		return fmt.Errorf("error reading llama-server chat response: %v", err)
	}

	return nil
}

type llamaServerToolCallAccumulator struct {
	index     int
	id        string
	name      string
	arguments string
}

type llamaServerChatToolCall struct {
	ID       string `json:"id,omitempty"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func accumulatedToolCalls(accs map[int]*llamaServerToolCallAccumulator) ([]api.ToolCall, error) {
	if len(accs) == 0 {
		return nil, nil
	}

	maxIndex := 0
	for index := range accs {
		maxIndex = max(maxIndex, index)
	}

	toolCalls := make([]api.ToolCall, 0, len(accs))
	for index := 0; index <= maxIndex; index++ {
		acc := accs[index]
		if acc == nil {
			continue
		}

		var args api.ToolCallFunctionArguments
		if strings.TrimSpace(acc.arguments) != "" {
			if err := json.Unmarshal([]byte(acc.arguments), &args); err != nil {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: %w", acc.name, err)
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			ID: acc.id,
			Function: api.ToolCallFunction{
				Index:     acc.index,
				Name:      acc.name,
				Arguments: args,
			},
		})
	}

	return toolCalls, nil
}

func (s *llamaServerRunner) llamaServerChatRequest(req ChatRequest, stream bool) (map[string]any, error) {
	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		converted, err := llamaServerChatMessage(MessageFromAPI(msg))
		if err != nil {
			return nil, err
		}
		messages = append(messages, converted)
	}

	body := map[string]any{
		"messages":          messages,
		"stream":            stream,
		"cache_prompt":      llamaServerCachePrompt(req.CacheReset),
		"n_predict":         req.Options.NumPredict,
		"n_keep":            req.Options.NumKeep,
		"temperature":       req.Options.Temperature,
		"top_k":             req.Options.TopK,
		"top_p":             req.Options.TopP,
		"min_p":             req.Options.MinP,
		"stop":              req.Options.Stop,
		"repeat_penalty":    req.Options.RepeatPenalty,
		"repeat_last_n":     req.Options.RepeatLastN,
		"frequency_penalty": req.Options.FrequencyPenalty,
		"presence_penalty":  req.Options.PresencePenalty,
		"typical_p":         req.Options.TypicalP,
		"seed":              req.Options.Seed,
	}
	if len(req.Tools) > 0 {
		body["tools"] = req.Tools
	}
	if req.Logprobs {
		body["logprobs"] = true
		body["top_logprobs"] = max(req.TopLogprobs, 1)
	}
	if kwargs := llamaServerChatTemplateKwargs(req.Think); kwargs != nil {
		body["chat_template_kwargs"] = kwargs
	}
	if format, err := llamaServerChatResponseFormat(req.Format); err != nil {
		return nil, err
	} else if format != nil {
		body["response_format"] = format
	}

	return body, nil
}

func llamaServerChatTemplateKwargs(think *api.ThinkValue) map[string]any {
	if think == nil {
		return nil
	}

	kwargs := map[string]any{
		"enable_thinking": think.Bool(),
	}
	if think.IsString() {
		if effort := think.String(); effort != "" {
			kwargs["reasoning_effort"] = effort
		}
	}
	return kwargs
}

func llamaServerChatMessage(msg Message) (map[string]any, error) {
	converted := map[string]any{
		"role": msg.Role,
	}
	if msg.ToolCallID != "" {
		converted["tool_call_id"] = msg.ToolCallID
	}
	if msg.ToolName != "" {
		converted["name"] = msg.ToolName
	}
	if len(msg.ToolCalls) > 0 {
		toolCalls, err := llamaServerChatToolCalls(msg.ToolCalls)
		if err != nil {
			return nil, err
		}
		converted["tool_calls"] = toolCalls
	}

	if len(msg.Media) == 0 {
		converted["content"] = msg.Content
		return converted, nil
	}

	parts := make([]map[string]any, 0, len(msg.Media)+1)
	if msg.Content != "" {
		parts = append(parts, map[string]any{
			"type": "text",
			"text": msg.Content,
		})
	}
	for _, media := range msg.Media {
		part, err := llamaServerChatMediaPart(media)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	converted["content"] = parts
	return converted, nil
}

func llamaServerChatMediaPart(media MediaData) (map[string]any, error) {
	format, isAudio := AudioFormat(media.Data)
	if media.Kind == MediaKindAudio {
		isAudio = true
		if format == "" {
			// llama-server sniffs the bytes; format is not checked.
			format = "wav"
		}
	}
	if isAudio {
		return map[string]any{
			"type": "input_audio",
			"input_audio": map[string]any{
				"data":   base64.StdEncoding.EncodeToString(media.Data),
				"format": format,
			},
		}, nil
	}

	data, err := llamaServerMediaBytes(media.Data)
	if err != nil {
		return nil, err
	}
	mime := http.DetectContentType(data)
	if !strings.HasPrefix(mime, "image/") {
		mime = "image/jpeg"
	}
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]any{
			"url": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data),
		},
	}, nil
}

func llamaServerMediaBytes(data []byte) ([]byte, error) {
	if http.DetectContentType(data) != "image/webp" {
		return data, nil
	}

	img, err := webp.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode WebP image: %w", err)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode WebP image as PNG: %w", err)
	}
	return buf.Bytes(), nil
}

func llamaServerChatToolCalls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	toolCalls := make([]llamaServerChatToolCall, len(tcs))
	for i, tc := range tcs {
		toolCalls[i].ID = api.EnsureToolCallID(tc.ID, i)
		toolCalls[i].Index = tc.Function.Index
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name

		args, err := json.Marshal(tc.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal tool call arguments for %q: %w", tc.Function.Name, err)
		}
		toolCalls[i].Function.Arguments = string(args)
	}

	return toolCalls, nil
}

func llamaServerChatResponseFormat(format json.RawMessage) (map[string]any, error) {
	if len(format) == 0 {
		return nil, nil
	}

	switch string(format) {
	case `null`, `""`:
		return nil, nil
	case `"json"`:
		return map[string]any{"type": "json_object"}, nil
	default:
		if format[0] != '{' {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		var schema map[string]any
		if err := json.Unmarshal(format, &schema); err != nil {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		return map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "schema",
				"schema": schema,
			},
		}, nil
	}
}

func (s *llamaServerRunner) Embedding(ctx context.Context, input string) ([]float32, int, error) {
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return nil, 0, err
	}
	defer s.sem.Release(1)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return nil, 0, err
	} else if status != ServerStatusReady {
		return nil, 0, fmt.Errorf("unexpected server status: %s", status)
	}

	// Use "input" field (not "content") to get the OAI-compatible response format
	// which includes tokens_evaluated for prompt token counting
	req := map[string]any{"input": input}
	if s.rawEmbeddings {
		req["embd_normalize"] = -1
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, 0, fmt.Errorf("error marshaling embed data: %w", err)
	}

	// Use /v1/embeddings (OAI-compatible) to get tokens_evaluated in the response
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, 0, fmt.Errorf("error creating embed request: %w", err)
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, 0, fmt.Errorf("do embedding request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, fmt.Errorf("error reading embed response: %w", err)
	}

	if resp.StatusCode >= 400 {
		statusCode, errMsg := normalizeEmbeddingError(resp.StatusCode, body)
		return nil, 0, api.StatusError{StatusCode: statusCode, ErrorMessage: errMsg}
	}

	// With "input" field, llama-server returns OAI-compatible format:
	//   {"data": [{"embedding": [0.1, ...], "tokens_evaluated": N}], "usage": {"prompt_tokens": N}}
	// With "content" field, it returns:
	//   [{"embedding": [[0.1, ...]], "index": 0}]
	var oaiResp struct {
		Data []struct {
			Embedding       json.RawMessage `json:"embedding"`
			TokensEvaluated int             `json:"tokens_evaluated"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &oaiResp); err == nil && len(oaiResp.Data) > 0 {
		var embedding []float32
		if err := json.Unmarshal(oaiResp.Data[0].Embedding, &embedding); err != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w", err)
		}
		promptTokens := oaiResp.Usage.PromptTokens
		if promptTokens == 0 {
			promptTokens = oaiResp.Data[0].TokensEvaluated
		}
		return embedding, promptTokens, nil
	}

	// Fallback: non-OAI array format [{"embedding": [[0.1, ...]], "index": 0}]
	var results []struct {
		Embedding json.RawMessage `json:"embedding"`
	}
	if err := json.Unmarshal(body, &results); err != nil {
		return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
	}
	if len(results) == 0 {
		return nil, 0, fmt.Errorf("empty embedding response")
	}

	var embedding []float32
	if err := json.Unmarshal(results[0].Embedding, &embedding); err != nil {
		var nested [][]float32
		if err2 := json.Unmarshal(results[0].Embedding, &nested); err2 != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w (also tried nested: %w)", err, err2)
		}
		if len(nested) > 0 {
			embedding = nested[0]
		}
	}

	return embedding, 0, nil
}

func normalizeEmbeddingError(statusCode int, body []byte) (int, string) {
	raw := strings.TrimSpace(string(body))
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = raw
	}

	if isEmbeddingInputLimitError(errMsg) || isEmbeddingInputLimitError(raw) {
		return http.StatusBadRequest, "the input length exceeds the context length"
	}

	return statusCode, errMsg
}

func extractLlamaServerErrorMessage(body []byte) string {
	var resp struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Error) == 0 {
		return ""
	}

	var msg string
	if err := json.Unmarshal(resp.Error, &msg); err == nil {
		return strings.TrimSpace(msg)
	}

	var nested struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(resp.Error, &nested); err == nil {
		return strings.TrimSpace(nested.Message)
	}

	return ""
}

func isEmbeddingInputLimitError(errMsg string) bool {
	msg := strings.ToLower(errMsg)
	return strings.Contains(msg, "too large") ||
		strings.Contains(msg, "context size") ||
		strings.Contains(msg, "context length") ||
		strings.Contains(msg, "physical batch size") ||
		strings.Contains(msg, "exceeds the available context")
}

func (s *llamaServerRunner) tokenize(ctx context.Context, content any, addSpecial bool, parseSpecial *bool) ([]int, error) {
	req := struct {
		Content      any   `json:"content"`
		AddSpecial   bool  `json:"add_special,omitempty"`
		ParseSpecial *bool `json:"parse_special,omitempty"`
	}{
		Content:      content,
		AddSpecial:   addSpecial,
		ParseSpecial: parseSpecial,
	}

	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/tokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("tokenize error: %s", body)
	}

	var result struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}

	return result.Tokens, nil
}

// tokenizeCacheMax bounds entry count; tokenizeCacheMaxBytes bounds retained key+value
// bytes. Callers memoise label / question text (a few hundred short strings), so a full
// reset on overflow only costs one cold request.
const (
	tokenizeCacheMax      = 4096
	tokenizeCacheMaxBytes = 1 << 20 // 1 MiB
	// tokenizeCacheSkipBytes: do not retain texts this long. Laya packing encodes the
	// per-request state through the same cache as static question text; unbounded state
	// retention would keep gigabytes of distinct documents for the runner's lifetime.
	tokenizeCacheSkipBytes = 4096
)

// tokenizeCache memoises text → token ids for one loaded model. llama-server /tokenize
// takes one text per call (an array content is concatenated, not batched), so repeated
// label text otherwise costs one HTTP round trip per use. Keep one cache per tokenize
// mode (parse_special etc.): the key is the text alone.
type tokenizeCache struct {
	mu    sync.Mutex
	m     map[string][]int
	bytes int
}

// tokenize returns the cached ids for text or calls fetch and caches its result.
// The returned slice is the caller's to modify.
func (c *tokenizeCache) tokenize(text string, fetch func() ([]int, error)) ([]int, error) {
	c.mu.Lock()
	ids, ok := c.m[text]
	c.mu.Unlock()
	if ok {
		return slices.Clone(ids), nil
	}
	ids, err := fetch()
	if err != nil {
		return nil, err
	}
	if len(text) > tokenizeCacheSkipBytes {
		return ids, nil
	}
	entryBytes := len(text) + 8*len(ids)
	c.mu.Lock()
	if c.m == nil || len(c.m) >= tokenizeCacheMax || c.bytes+entryBytes > tokenizeCacheMaxBytes {
		c.m = make(map[string][]int)
		c.bytes = 0
	}
	c.m[text] = slices.Clone(ids)
	c.bytes += entryBytes
	c.mu.Unlock()
	return ids, nil
}

// Tokenize calls llama-server's /tokenize endpoint.
func (s *llamaServerRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenize(ctx, content, false, nil)
}

// Detokenize calls llama-server's /detokenize endpoint.
func (s *llamaServerRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	data, err := json.Marshal(map[string][]int{"tokens": tokens})
	if err != nil {
		return "", err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/detokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return "", err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("detokenize error: %s", body)
	}

	var result struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}

	return result.Content, nil
}
