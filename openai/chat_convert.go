package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type chatContentPart struct {
	kind  string
	text  string
	image api.ImageData
	video api.VideoData
	audio api.AudioData
}

func convertChatMessages(ctx context.Context, in []Message) ([]api.Message, error) {
	var messages []api.Message
	for _, msg := range in {
		toolName := ""
		if strings.ToLower(msg.Role) == "tool" {
			toolName = msg.Name
			if toolName == "" && msg.ToolCallID != "" {
				toolName = nameFromToolCallID(in, msg.ToolCallID)
			}
		}
		content := msg.Content
		if parts, ok := content.([]any); ok && len(parts) == 0 && len(msg.ToolCalls) > 0 {
			content = ""
		}
		switch content := content.(type) {
		case string:
			toolCalls, err := FromCompletionToolCall(msg.ToolCalls)
			if err != nil {
				return nil, err
			}
			messages = append(messages, api.Message{
				Role:       msg.Role,
				Content:    content,
				Thinking:   msg.Reasoning,
				ToolCalls:  toolCalls,
				ToolName:   toolName,
				ToolCallID: msg.ToolCallID,
			})
		case []any:
			// Tool results: emit per-part messages so images/video/audio keep their
			// position among text (#18722). Text-only tool parts merge into one
			// message. Non-tool array content still bags into one message (zerollama
			// video/audio chat path).
			if strings.ToLower(msg.Role) == "tool" {
				toolMsgs, err := convertToolArrayMessage(ctx, msg, content, toolName)
				if err != nil {
					return nil, err
				}
				messages = append(messages, toolMsgs...)
			} else {
				m, err := convertMultiPartMessage(ctx, msg, content)
				if err != nil {
					return nil, err
				}
				messages = append(messages, m)
			}
			if err := attachChatMessageToolCalls(messages, msg, toolName); err != nil {
				return nil, err
			}
		default:
			// content is only optional if tool calls are present
			if msg.ToolCalls == nil {
				return nil, fmt.Errorf("invalid message content type: %T", content)
			}
			toolCalls, err := FromCompletionToolCall(msg.ToolCalls)
			if err != nil {
				return nil, err
			}
			messages = append(messages, api.Message{
				Role:       msg.Role,
				Thinking:   msg.Reasoning,
				ToolCalls:  toolCalls,
				ToolCallID: msg.ToolCallID,
			})
		}
	}
	return messages, nil
}

func convertToolArrayMessage(ctx context.Context, msg Message, content []any, toolName string) ([]api.Message, error) {
	var parts []api.Message
	for _, c := range content {
		part, err := parseChatContentPart(ctx, c)
		if err != nil {
			return nil, err
		}
		switch part.kind {
		case "text":
			parts = append(parts, api.Message{Role: msg.Role, Content: part.text})
		case "image_url":
			parts = append(parts, api.Message{Role: msg.Role, Images: []api.ImageData{part.image}})
		case "video_url":
			parts = append(parts, api.Message{Role: msg.Role, Videos: []api.VideoData{part.video}})
		case "input_audio":
			parts = append(parts, api.Message{Role: msg.Role, AudioClips: []api.AudioData{part.audio}})
		}
	}
	hasMedia := slices.ContainsFunc(parts, func(m api.Message) bool {
		return len(m.Images) > 0 || len(m.Videos) > 0 || len(m.AudioClips) > 0
	})
	if hasMedia {
		for i := range parts {
			parts[i].ToolName = toolName
			parts[i].ToolCallID = msg.ToolCallID
		}
		return parts, nil
	}
	if len(parts) > 0 || toolName != "" || msg.ToolCallID != "" {
		var sb strings.Builder
		for _, part := range parts {
			sb.WriteString(part.Content)
		}
		return []api.Message{{
			Role:       msg.Role,
			Content:    sb.String(),
			ToolName:   toolName,
			ToolCallID: msg.ToolCallID,
		}}, nil
	}
	return nil, nil
}

func convertMultiPartMessage(ctx context.Context, msg Message, content []any) (api.Message, error) {
	var textParts []string
	var images []api.ImageData
	var videos []api.VideoData
	var audioClips []api.AudioData
	for _, c := range content {
		part, err := parseChatContentPart(ctx, c)
		if err != nil {
			return api.Message{}, err
		}
		switch part.kind {
		case "text":
			textParts = append(textParts, part.text)
		case "image_url":
			images = append(images, part.image)
		case "video_url":
			videos = append(videos, part.video)
		case "input_audio":
			audioClips = append(audioClips, part.audio)
		}
	}
	return api.Message{
		Role:       msg.Role,
		Content:    joinedTextParts(textParts),
		Images:     images,
		AudioClips: audioClips,
		Videos:     videos,
	}, nil
}

func parseChatContentPart(ctx context.Context, raw any) (chatContentPart, error) {
	data, ok := raw.(map[string]any)
	if !ok {
		return chatContentPart{}, errors.New("invalid message format")
	}
	switch data["type"] {
	case "text":
		text, ok := data["text"].(string)
		if !ok {
			return chatContentPart{}, errors.New("invalid message format")
		}
		return chatContentPart{kind: "text", text: text}, nil
	case "image_url":
		url, err := extractMediaPartURL(data["image_url"])
		if err != nil {
			return chatContentPart{}, err
		}
		img, err := decodeImageURL(url)
		if err != nil {
			return chatContentPart{}, err
		}
		return chatContentPart{kind: "image_url", image: img}, nil
	case "video_url":
		videoURL, err := extractMediaPartURL(data["video_url"])
		if err != nil {
			return chatContentPart{}, err
		}
		vb, err := decodeVideoURL(ctx, videoURL)
		if err != nil {
			return chatContentPart{}, err
		}
		return chatContentPart{kind: "video_url", video: vb}, nil
	case "input_audio":
		audioMap, ok := data["input_audio"].(map[string]any)
		if !ok {
			return chatContentPart{}, errors.New("invalid input_audio format")
		}
		b64Data, ok := audioMap["data"].(string)
		if !ok {
			return chatContentPart{}, errors.New("invalid input_audio format: missing data")
		}
		audioBytes, err := base64.StdEncoding.DecodeString(b64Data)
		if err != nil {
			return chatContentPart{}, fmt.Errorf("invalid input_audio base64 data: %w", err)
		}
		return chatContentPart{kind: "input_audio", audio: audioBytes}, nil
	default:
		return chatContentPart{}, errors.New("invalid message format")
	}
}

func extractMediaPartURL(raw any) (string, error) {
	if urlMap, ok := raw.(map[string]any); ok {
		if url, ok := urlMap["url"].(string); ok {
			return url, nil
		}
		return "", errors.New("invalid message format")
	}
	if url, ok := raw.(string); ok {
		return url, nil
	}
	return "", errors.New("invalid message format")
}

func attachChatMessageToolCalls(messages []api.Message, msg Message, toolName string) error {
	if len(messages) == 0 || len(msg.ToolCalls) == 0 {
		return nil
	}
	toolCalls, err := FromCompletionToolCall(msg.ToolCalls)
	if err != nil {
		return err
	}
	last := &messages[len(messages)-1]
	last.ToolCalls = toolCalls
	last.ToolName = toolName
	last.ToolCallID = msg.ToolCallID
	last.Thinking = msg.Reasoning
	return nil
}

func buildChatOptions(r ChatCompletionRequest) (map[string]any, error) {
	options := make(map[string]any)

	switch stop := r.Stop.(type) {
	case string:
		options["stop"] = []string{stop}
	case []any:
		var stops []string
		for _, s := range stop {
			if str, ok := s.(string); ok {
				stops = append(stops, str)
			}
		}
		options["stop"] = stops
	}

	samplingOpts{
		Temperature:         r.Temperature,
		TopP:                r.TopP,
		MinP:                r.MinP,
		TypicalP:            r.TypicalP,
		FrequencyPenalty:    r.FrequencyPenalty,
		PresencePenalty:     r.PresencePenalty,
		RepetitionPenalty:   r.RepetitionPenalty,
		RepeatPenalty:       r.RepeatPenalty,
		TopK:                r.TopK,
		Seed:                r.Seed,
		MaxTokens:           r.MaxTokens,
		MaxCompletionTokens: r.MaxCompletionTokens,
	}.apply(options)

	if r.Options != nil {
		for k, v := range r.Options {
			options[k] = v
		}
	}
	// Top-level prompt_cache_key wins over options map — explicit agent thread id for caches.
	// SGLang session_id (#29436) fills the same slot when prompt_cache_key is omitted.
	if r.PromptCacheKey != nil && strings.TrimSpace(*r.PromptCacheKey) != "" {
		options["prompt_cache_key"] = strings.TrimSpace(*r.PromptCacheKey)
	} else if r.SessionID != nil && strings.TrimSpace(*r.SessionID) != "" {
		options["prompt_cache_key"] = strings.TrimSpace(*r.SessionID)
	}
	// llama.cpp cache_prompt:false = force miss; cache_prompt:true = reuse (default).
	// Explicit options.cache_reset / zerollama.cache_reset already in options wins.
	if r.CachePrompt != nil && !*r.CachePrompt {
		if _, has := options["cache_reset"]; !has {
			options["cache_reset"] = true
		}
	}
	if r.EnablePrefixMMCache != nil && *r.EnablePrefixMMCache {
		options["enable_prefix_mm_cache"] = true
	}
	if r.CacheSalt != nil && strings.TrimSpace(*r.CacheSalt) != "" {
		options["cache_salt"] = strings.TrimSpace(*r.CacheSalt)
	}
	if r.EnablePLD != nil {
		options["enable_pld"] = *r.EnablePLD
	}
	if r.EnableMTP != nil {
		options["enable_mtp"] = *r.EnableMTP
	}
	if r.EnableDrafter != nil {
		options["enable_drafter"] = *r.EnableDrafter
	}
	if err := putLogitBias(options, r.LogitBias); err != nil {
		return nil, err
	}
	return options, nil
}

func resolveChatFormat(r ChatCompletionRequest) (json.RawMessage, error) {
	var format json.RawMessage
	if r.ResponseFormat != nil {
		format = formatFromStructuredOutput(r.ResponseFormat.Type, r.ResponseFormat.JsonSchema, r.ResponseFormat.Schema)
	}
	// Native format (incl. GBNF) wins when set — OpenAI response_format has no GBNF type.
	if len(r.Format) > 0 {
		format = r.Format
	}
	if len(r.Tools) > 0 && formatHasGrammar(format) {
		return nil, fmt.Errorf("grammar is not supported together with tools")
	}
	return format, nil
}

func resolveChatThinking(r ChatCompletionRequest, thinking ...*model.Thinking) (*api.ThinkValue, bool, error) {
	// OpenAI reasoning_* / enable_thinking / chat_template_kwargs are soft on
	// non-thinking models (ThinkFromAlias). Explicit top-level think is native-strict
	// (same as /api/chat) — not ThinkFromAlias.
	// WHY Think first: once bound on /v1 it is the most explicit native shape;
	// reasoning_budget_tokens then reasoning_* / enable_thinking are aliases.
	if r.Think != nil && r.Think.Value != nil {
		if !r.Think.IsValid() {
			return nil, false, fmt.Errorf("invalid think value: must be boolean or \"high\", \"medium\", \"low\"")
		}
		return r.Think, false, nil
	}

	if t, err := thinkFromReasoningBudget(r.ReasoningBudgetTokens); err != nil {
		return nil, false, err
	} else if t != nil {
		return t, true, nil
	}

	var effort string
	if r.Reasoning != nil {
		effort = r.Reasoning.Effort
	} else if r.ReasoningEffort != nil {
		effort = *r.ReasoningEffort
	}
	if t, err := thinkFromReasoningEffort(effort, thinking...); err != nil {
		return nil, false, err
	} else if t != nil {
		return t, true, nil
	}

	// Harness aliases (chat_template_kwargs / enable_thinking) after OpenAI reasoning_*.
	if t, err := thinkFromEnableThinkingAliases(r.EnableThinking, r.ChatTemplateKwargs); err != nil {
		return nil, false, err
	} else if t != nil {
		return t, true, nil
	}

	return nil, false, nil
}
