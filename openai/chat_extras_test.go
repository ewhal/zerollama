package openai

import (
	"strings"
	"testing"
)

func TestBindChatCompletionRequest_extraBody(t *testing.T) {
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"stream": true,
		"extra_body": {
			"prompt_cache_key": "hermes:agent:main:cli:1",
			"keep_alive": "30m",
			"enable_prefix_mm_cache": true,
			"options": {
				"num_ctx": 131072,
				"prompt_cache_key": "hermes:agent:main:cli:1"
			}
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	if req.PromptCacheKey == nil || *req.PromptCacheKey != "hermes:agent:main:cli:1" {
		t.Fatalf("PromptCacheKey=%v", req.PromptCacheKey)
	}
	if req.KeepAlive == nil {
		t.Fatal("KeepAlive nil")
	}
	if req.EnablePrefixMMCache == nil || !*req.EnablePrefixMMCache {
		t.Fatalf("EnablePrefixMMCache=%v", req.EnablePrefixMMCache)
	}
	if req.Options["num_ctx"] != float64(131072) {
		t.Fatalf("num_ctx=%v", req.Options["num_ctx"])
	}
	out, err := FromChatRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if out.Options["prompt_cache_key"] != "hermes:agent:main:cli:1" {
		t.Fatalf("options prompt_cache_key=%v", out.Options["prompt_cache_key"])
	}
}

func TestBindChatCompletionRequest_extraBodyZerollamaQoS(t *testing.T) {
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {
			"zerollama": {
				"qos_class": "auxiliary",
				"session_group": "my-harness",
				"cache_scope": "shared"
			}
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "auxiliary" || z["session_group"] != "my-harness" {
		t.Fatalf("zerollama=%v", z)
	}
}

func TestBindChatCompletionRequest_TopLevelFlatQoS(t *testing.T) {
	// OpenAI SDK flattens extra_body.{qos_class,project_*} onto the HTTP root.
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"qos_class": "auxiliary",
		"project_id": "hermes-lean",
		"project_name": "discord:dm:123"
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "auxiliary" || z["project_id"] != "hermes-lean" || z["project_name"] != "discord:dm:123" {
		t.Fatalf("zerollama=%v", z)
	}
}

func TestBindChatCompletionRequest_TopLevelZerollamaObject(t *testing.T) {
	// SDK flattens extra_body.zerollama → top-level "zerollama".
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"zerollama": {
			"qos_class": "interactive",
			"project_id": "hermes-lean"
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "interactive" || z["project_id"] != "hermes-lean" {
		t.Fatalf("zerollama=%v", z)
	}
}

func TestBindChatCompletionRequest_FlatExtraBodyQoS(t *testing.T) {
	// Nested extra_body without SDK flatten — flat keys must still lift.
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {
			"qos_class": "background",
			"project_name": "batch"
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "background" || z["project_name"] != "batch" {
		t.Fatalf("zerollama=%v", z)
	}
}

func TestBindChatCompletionRequest_NestedZerollamaWinsOverFlat(t *testing.T) {
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"qos_class": "background",
		"options": {
			"zerollama": {"qos_class": "interactive", "project_id": "main"}
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "interactive" || z["project_id"] != "main" {
		t.Fatalf("nested must win over flat: zerollama=%v", z)
	}
}

func TestBindChatCompletionRequest_NestedZerollamaWinsOverTopLevelObject(t *testing.T) {
	body := []byte(`{
		"model": "gemma4:26b-optiq",
		"messages": [{"role":"user","content":"hi"}],
		"zerollama": {"qos_class": "background", "project_name": "from-top"},
		"options": {
			"zerollama": {"qos_class": "interactive", "project_id": "main"}
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	z, ok := req.Options["zerollama"].(map[string]any)
	if !ok {
		t.Fatalf("options=%v", req.Options)
	}
	if z["qos_class"] != "interactive" {
		t.Fatalf("options.zerollama must win over top-level zerollama: %v", z)
	}
	if z["project_id"] != "main" {
		t.Fatalf("project_id=%v", z["project_id"])
	}
	if z["project_name"] != "from-top" {
		t.Fatalf("top-level-only keys should underlay: %v", z)
	}
}

func TestBindChatCompletionRequest_extraBodySampling(t *testing.T) {
	req, err := BindChatCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {"top_k": 20, "min_p": 0.05, "max_completion_tokens": 64}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	out, err := FromChatRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := out.Options["top_k"].(int); !ok || v != 20 {
		t.Fatalf("top_k = %v", out.Options["top_k"])
	}
	if v, ok := out.Options["min_p"].(float64); !ok || v != 0.05 {
		t.Fatalf("min_p = %v", out.Options["min_p"])
	}
	if v, ok := out.Options["num_predict"].(int); !ok || v != 64 {
		t.Fatalf("num_predict = %v", out.Options["num_predict"])
	}
}

func TestBindChatCompletionRequest_extraBodyCompressionAndStreamUsage(t *testing.T) {
	req, err := BindChatCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {
			"compression": {"elide_from": 4, "mode": "placeholder", "enabled": true},
			"stream_options": {"include_usage": true}
		}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if req.Compression == nil || req.Compression.ElideFrom == nil || *req.Compression.ElideFrom != 4 {
		t.Fatalf("compression %+v", req.Compression)
	}
	if req.StreamOptions == nil || !req.StreamOptions.IncludeUsage {
		t.Fatalf("stream_options %+v", req.StreamOptions)
	}
	out, err := FromChatRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if out.Compression == nil || out.Compression.ElideFrom == nil || *out.Compression.ElideFrom != 4 {
		t.Fatalf("api compression %+v", out.Compression)
	}
}

func TestBindChatCompletionRequest_extraBodyContinueAndDrafter(t *testing.T) {
	req, err := BindChatCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {"continue_final_message": true, "enable_drafter": false}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if !req.ContinueFinalMessage {
		t.Fatal("continue_final_message from extra_body")
	}
	out, err := FromChatRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if out.EnableDrafter == nil || *out.EnableDrafter {
		t.Fatalf("EnableDrafter = %v", out.EnableDrafter)
	}
}

func TestBindCompletionRequest_extraBodyN(t *testing.T) {
	req, err := BindCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"prompt": "hi",
		"extra_body": {"n": 2}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	_, err = FromCompleteRequest(req)
	if err == nil || !strings.Contains(err.Error(), "n=2") {
		t.Fatalf("err = %v", err)
	}
}

func TestBindCompletionRequest_extraBodyBestOf(t *testing.T) {
	req, err := BindCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"prompt": "hi",
		"extra_body": {"best_of": 2}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	_, err = FromCompleteRequest(req)
	if err == nil || !strings.Contains(err.Error(), "best_of=2") {
		t.Fatalf("err = %v", err)
	}
}

func TestBindCompletionRequest_extraBodySampling(t *testing.T) {
	req, err := BindCompletionRequest([]byte(`{
		"model": "qwen2.5:0.5b",
		"prompt": "hi",
		"extra_body": {"top_k": 15, "enable_pld": false}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	out, err := FromCompleteRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	if v, ok := out.Options["top_k"].(int); !ok || v != 15 {
		t.Fatalf("top_k = %v", out.Options["top_k"])
	}
	if out.EnablePLD == nil || *out.EnablePLD {
		t.Fatalf("EnablePLD = %v", out.EnablePLD)
	}
}

func TestBindChatCompletionRequest_extraBodyStore(t *testing.T) {
	req, err := BindChatCompletionRequest([]byte(`{
		"model": "m",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {"store": true}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	_, err = FromChatRequest(req)
	if err == nil || !strings.Contains(err.Error(), "store:true") {
		t.Fatalf("err = %v", err)
	}
}

func TestBindChatCompletionRequest_TopLevelSleepSteerAndNeurons(t *testing.T) {
	body := []byte(`{
		"model": "qwen3.5:9b",
		"messages": [{"role":"user","content":"hi"}],
		"sleep_namespace": "  ops-concise  ",
		"sleep_steer_disable": true,
		"neurons": [{"layer": 1, "n": 42, "raw": 0.25}]
	}`)
	if err := CheckUnknownChatCompletionFields(body); err != nil {
		t.Fatalf("unexpected unknown-field error: %v", err)
	}
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatalf("BindChatCompletionRequest: %v", err)
	}
	if req.Options["sleep_namespace"] != "ops-concise" {
		t.Fatalf("sleep_namespace = %v, want ops-concise", req.Options["sleep_namespace"])
	}
	if req.Options["sleep_steer_disable"] != true {
		t.Fatalf("sleep_steer_disable = %v, want true", req.Options["sleep_steer_disable"])
	}
	neurons, ok := req.Options["neurons"].([]any)
	if !ok || len(neurons) != 1 {
		t.Fatalf("neurons = %#v, want 1-element slice", req.Options["neurons"])
	}
	out, err := FromChatRequest(req)
	if err != nil {
		t.Fatalf("FromChatRequest: %v", err)
	}
	if out.Options["sleep_namespace"] != "ops-concise" {
		t.Fatalf("out sleep_namespace = %v", out.Options["sleep_namespace"])
	}
	if out.Options["sleep_steer_disable"] != true {
		t.Fatalf("out sleep_steer_disable = %v", out.Options["sleep_steer_disable"])
	}
	if ns, ok := out.Options["neurons"].([]any); !ok || len(ns) != 1 {
		t.Fatalf("out neurons = %#v", out.Options["neurons"])
	}
}

func TestBindChatCompletionRequest_ExtraBodySleepSteerAndNeurons(t *testing.T) {
	body := []byte(`{
		"model": "qwen3.5:9b",
		"messages": [{"role":"user","content":"hi"}],
		"extra_body": {
			"sleep_namespace": "  coding-ns  ",
			"sleep_steer_disable": false,
			"neurons": [{"layer": 3, "n": 7, "raw": -0.1}]
		}
	}`)
	req, err := BindChatCompletionRequest(body)
	if err != nil {
		t.Fatalf("BindChatCompletionRequest: %v", err)
	}
	if req.Options["sleep_namespace"] != "coding-ns" {
		t.Fatalf("sleep_namespace = %v, want coding-ns", req.Options["sleep_namespace"])
	}
	if req.Options["sleep_steer_disable"] != false {
		t.Fatalf("sleep_steer_disable = %v, want false", req.Options["sleep_steer_disable"])
	}
	if ns, ok := req.Options["neurons"].([]any); !ok || len(ns) != 1 {
		t.Fatalf("neurons = %#v, want 1-element slice", req.Options["neurons"])
	}
}

func TestBindChatCompletionRequest_SleepSteerPrecedence(t *testing.T) {
	t.Run("explicit options wins over top-level and extra_body", func(t *testing.T) {
		body := []byte(`{
			"model": "qwen3.5:9b",
			"messages": [{"role":"user","content":"hi"}],
			"sleep_namespace": "from-top",
			"sleep_steer_disable": true,
			"neurons": [{"layer": 0, "n": 1, "raw": 0.1}],
			"options": {
				"sleep_namespace": "from-options",
				"sleep_steer_disable": false,
				"neurons": [{"layer": 9, "n": 9, "raw": 0.9}]
			},
			"extra_body": {
				"sleep_namespace": "from-extra",
				"sleep_steer_disable": true,
				"neurons": [{"layer": 2, "n": 2, "raw": 0.2}]
			}
		}`)
		req, err := BindChatCompletionRequest(body)
		if err != nil {
			t.Fatal(err)
		}
		if req.Options["sleep_namespace"] != "from-options" {
			t.Fatalf("sleep_namespace = %v, want from-options", req.Options["sleep_namespace"])
		}
		if req.Options["sleep_steer_disable"] != false {
			t.Fatalf("sleep_steer_disable = %v, want false", req.Options["sleep_steer_disable"])
		}
		ns, ok := req.Options["neurons"].([]any)
		if !ok || len(ns) != 1 {
			t.Fatalf("neurons = %#v", req.Options["neurons"])
		}
		if m, ok := ns[0].(map[string]any); !ok || m["layer"] != float64(9) {
			t.Fatalf("neurons[0] = %#v, want layer 9", ns[0])
		}
	})

	t.Run("blank sleep_namespace is ignored", func(t *testing.T) {
		body := []byte(`{
			"model": "qwen3.5:9b",
			"messages": [{"role":"user","content":"hi"}],
			"sleep_namespace": "   "
		}`)
		req, err := BindChatCompletionRequest(body)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := req.Options["sleep_namespace"]; ok {
			t.Fatalf("blank sleep_namespace should be ignored, got %v", req.Options["sleep_namespace"])
		}
	})
}
