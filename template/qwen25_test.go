package template

import (
	"bytes"
	"encoding/json"
	"github.com/ollama/ollama/api"
	"strings"
	"testing"
)

func TestQwen25DetectionAndRendering(t *testing.T) {
	var entries []struct {
		Name     string `json:"name"`
		Template string `json:"template"`
	}
	if err := json.Unmarshal(indexBytes, &entries); err != nil {
		t.Fatal(err)
	}
	var source string
	for _, e := range entries {
		if e.Name == "qwen2.5-instruct" {
			source = e.Template
			break
		}
	}
	if source == "" {
		t.Fatal("missing pinned HF template")
	}
	named, err := Named(source)
	if err != nil || named.Name != "qwen2.5-instruct" {
		t.Fatalf("detection: %v %v", named, err)
	}
	tmpl, err := Parse(string(named.Bytes))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name     string
		messages []api.Message
		want     string
	}{
		{"default system", []api.Message{{Role: "user", Content: "code?"}}, "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\ncode?<|im_end|>\n<|im_start|>assistant\n"},
		{"explicit system", []api.Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "code?"}}, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\ncode?<|im_end|>\n<|im_start|>assistant\n"},
		{"group tool results", []api.Message{{Role: "system", Content: "S"}, {Role: "tool", Content: "one"}, {Role: "tool", Content: "two"}, {Role: "user", Content: "next"}}, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var b bytes.Buffer
			if err := tmpl.Execute(&b, Values{Messages: tc.messages}); err != nil {
				t.Fatal(err)
			}
			if b.String() != tc.want {
				t.Fatalf("got %q\nwant %q", b.String(), tc.want)
			}
		})
	}
	if !strings.Contains(string(named.Bytes), "<tool_call>") {
		t.Fatal("missing tool call formatting")
	}
}

func TestQwen25ToolCallsAndDefinitions(t *testing.T) {
	raw, err := templatesFS.ReadFile("qwen2.5-instruct.gotmpl")
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := Parse(string(raw))
	if err != nil {
		t.Fatal(err)
	}
	var messages []api.Message
	if err := json.Unmarshal([]byte(`[{"role":"user","content":"weather?"},{"role":"assistant","tool_calls":[{"function":{"name":"weather","arguments":{"city":"Brisbane"}}}]},{"role":"tool","content":"sunny"}]`), &messages); err != nil {
		t.Fatal(err)
	}
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := tmpl.Execute(&b, Values{Messages: messages, Tools: tools}); err != nil {
		t.Fatal(err)
	}
	out := b.String()
	if !strings.Contains(out, "<tools>\n{\"type\":\"function\"") || !strings.Contains(out, "<|im_start|>assistant\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\":\"Brisbane\"}}\n</tool_call><|im_end|>\n") {
		t.Fatalf("missing tool schema or call: %s", out)
	}
	if !strings.HasSuffix(out, "<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n") {
		t.Fatalf("tool result grouping: %s", out)
	}
}
