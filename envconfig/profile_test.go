package envconfig

import (
	"os"
	"reflect"
	"strings"
	"testing"
)

func unsetServeProfileEnv(t *testing.T) {
	t.Helper()
	keys := map[string]struct{}{
		ServeProfileEnvVar:               {},
		"ZEROLLAMA_GPU_PROFILE":          {},
		"ZEROLLAMA_LLAMA_FORK":           {},
		"ZEROLLAMA_LLAMA_FORK_AUTO_VRAM": {},
		"ZEROLLAMA_LLAMA_FORK_PROFILE":   {},
		"GGML_CUDA_USE_GRAPHS":           {},
	}
	for _, p := range KnownServeProfiles() {
		desc, _ := DescribeServeProfile(p)
		for k := range desc {
			keys[k] = struct{}{}
		}
	}
	for k := range keys {
		prev, existed := os.LookupEnv(k)
		_ = os.Unsetenv(k)
		k, prev, existed := k, prev, existed
		t.Cleanup(func() {
			if existed {
				_ = os.Setenv(k, prev)
			} else {
				_ = os.Unsetenv(k)
			}
		})
	}
}

func TestKnownServeProfiles(t *testing.T) {
	got := KnownServeProfiles()
	want := []string{"default", "agent", "low-vram", "throughput"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("KnownServeProfiles() = %v, want %v", got, want)
	}
	// Mutating the returned slice must not affect subsequent calls.
	got[0] = "mutated"
	if again := KnownServeProfiles(); again[0] != "default" {
		t.Fatalf("KnownServeProfiles() returned shared backing slice: %v", again)
	}
}

func TestDescribeServeProfile(t *testing.T) {
	if desc, ok := DescribeServeProfile(""); !ok || len(desc) != 0 {
		t.Fatalf("DescribeServeProfile(\"\") = (%v, %v), want empty map, true", desc, ok)
	}
	if desc, ok := DescribeServeProfile("default"); !ok || len(desc) != 0 {
		t.Fatalf("DescribeServeProfile(\"default\") = (%v, %v), want empty map, true", desc, ok)
	}

	agentDesc, ok := DescribeServeProfile("  AGENT  ")
	if !ok {
		t.Fatal("DescribeServeProfile(\"AGENT\") returned ok=false")
	}
	if agentDesc["ZEROLLAMA_L3_PROFILE"] != "agent" {
		t.Fatalf("agent ZEROLLAMA_L3_PROFILE = %q, want agent", agentDesc["ZEROLLAMA_L3_PROFILE"])
	}
	if agentDesc["ZEROLLAMA_CHAT_COMPRESSION"] != "1" {
		t.Fatalf("agent ZEROLLAMA_CHAT_COMPRESSION = %q, want 1", agentDesc["ZEROLLAMA_CHAT_COMPRESSION"])
	}
	// Mutating returned map must not leak into package state.
	agentDesc["ZEROLLAMA_L3_PROFILE"] = "mutated"
	agentDesc2, _ := DescribeServeProfile("agent")
	if agentDesc2["ZEROLLAMA_L3_PROFILE"] != "agent" {
		t.Fatalf("DescribeServeProfile returned shared map: %v", agentDesc2)
	}

	lowDesc, ok := DescribeServeProfile("low-vram")
	if !ok {
		t.Fatal("DescribeServeProfile(\"low-vram\") returned ok=false")
	}
	vramDesc, ok := DescribeServeProfile("vram")
	if !ok {
		t.Fatal("DescribeServeProfile(\"vram\") alias returned ok=false")
	}
	if !reflect.DeepEqual(lowDesc, vramDesc) {
		t.Fatalf("vram alias mismatch: low-vram=%v vram=%v", lowDesc, vramDesc)
	}

	if desc, ok := DescribeServeProfile("nonexistent"); ok || desc != nil {
		t.Fatalf("DescribeServeProfile(\"nonexistent\") = (%v, %v), want nil, false", desc, ok)
	}
}

func TestApplyServeProfile_DefaultAndEmptyNoOp(t *testing.T) {
	unsetServeProfileEnv(t)

	for _, name := range []string{"", "   ", "default", "DEFAULT"} {
		applied, err := ApplyServeProfile(name)
		if err != nil {
			t.Fatalf("ApplyServeProfile(%q) unexpected error: %v", name, err)
		}
		if len(applied) != 0 {
			t.Fatalf("ApplyServeProfile(%q) applied = %v, want empty", name, applied)
		}
	}
	if _, ok := os.LookupEnv("ZEROLLAMA_L3_PROFILE"); ok {
		t.Fatal("default profile should not set ZEROLLAMA_L3_PROFILE")
	}
}

func TestApplyServeProfile_Agent(t *testing.T) {
	unsetServeProfileEnv(t)

	applied, err := ApplyServeProfile("agent")
	if err != nil {
		t.Fatalf("ApplyServeProfile(\"agent\") error: %v", err)
	}

	expected, _ := DescribeServeProfile("agent")
	if !reflect.DeepEqual(applied, expected) {
		t.Fatalf("applied = %v, want %v", applied, expected)
	}

	for k, want := range expected {
		if got, ok := os.LookupEnv(k); !ok || got != want {
			t.Errorf("env %s = (%q, %v), want (%q, true)", k, got, ok, want)
		}
	}

	// Verify real envconfig getters observe the applied defaults.
	if !ChatCompression() {
		t.Error("ChatCompression() = false, want true")
	}
	if !ToolAutocorrect() {
		t.Error("ToolAutocorrect() = false, want true")
	}
	if !MultiUserCache() {
		t.Error("MultiUserCache() = false, want true")
	}
	if !AgentCacheRuntimeEnabled() {
		t.Error("AgentCacheRuntimeEnabled() = false, want true")
	}
	if got := InferenceProfileRequested(); got != InferenceProfileAgent {
		t.Errorf("InferenceProfileRequested() = %q, want %q", got, InferenceProfileAgent)
	}
}

func TestApplyServeProfile_ExplicitOperatorEnvAlwaysWins(t *testing.T) {
	unsetServeProfileEnv(t)

	// Explicit non-empty override AND explicit empty string override must both win.
	t.Setenv("ZEROLLAMA_CHAT_COMPRESSION", "0")
	t.Setenv("ZEROLLAMA_LLAMA_CACHE_DISK", "0")
	t.Setenv("OLLAMA_MULTIUSER_CACHE", "")

	applied, err := ApplyServeProfile("agent")
	if err != nil {
		t.Fatalf("ApplyServeProfile(\"agent\") error: %v", err)
	}

	if got := os.Getenv("ZEROLLAMA_CHAT_COMPRESSION"); got != "0" {
		t.Fatalf("explicit ZEROLLAMA_CHAT_COMPRESSION overwritten: %q", got)
	}
	if got := os.Getenv("ZEROLLAMA_LLAMA_CACHE_DISK"); got != "0" {
		t.Fatalf("explicit ZEROLLAMA_LLAMA_CACHE_DISK overwritten: %q", got)
	}
	if got, ok := os.LookupEnv("OLLAMA_MULTIUSER_CACHE"); !ok || got != "" {
		t.Fatalf("explicit empty OLLAMA_MULTIUSER_CACHE overwritten: (%q, %v)", got, ok)
	}
	if _, wasApplied := applied["ZEROLLAMA_CHAT_COMPRESSION"]; wasApplied {
		t.Error("ZEROLLAMA_CHAT_COMPRESSION should not appear in applied map")
	}
	if _, wasApplied := applied["ZEROLLAMA_LLAMA_CACHE_DISK"]; wasApplied {
		t.Error("ZEROLLAMA_LLAMA_CACHE_DISK should not appear in applied map")
	}
	if _, wasApplied := applied["OLLAMA_MULTIUSER_CACHE"]; wasApplied {
		t.Error("OLLAMA_MULTIUSER_CACHE should not appear in applied map")
	}
	// Unset vars should still be applied.
	if applied["ZEROLLAMA_L3_PROFILE"] != "agent" {
		t.Fatalf("ZEROLLAMA_L3_PROFILE not applied: %v", applied)
	}
	if ChatCompression() {
		t.Error("ChatCompression() should remain false with explicit ZEROLLAMA_CHAT_COMPRESSION=0")
	}
}

func TestApplyServeProfile_LowVRAM(t *testing.T) {
	unsetServeProfileEnv(t)

	applied, err := ApplyServeProfile("low-vram")
	if err != nil {
		t.Fatalf("ApplyServeProfile(\"low-vram\") error: %v", err)
	}

	expected, _ := DescribeServeProfile("low-vram")
	if !reflect.DeepEqual(applied, expected) {
		t.Fatalf("applied = %v, want %v", applied, expected)
	}
	if got := KvCacheType(); got != "q8_0" {
		t.Errorf("KvCacheType() = %q, want q8_0", got)
	}
	if !FlashAttention(false) {
		t.Error("FlashAttention(false) = false, want true")
	}
	if got := MaxRunners(); got != 1 {
		t.Errorf("MaxRunners() = %d, want 1", got)
	}
	if got := NumParallel(); got != 1 {
		t.Errorf("NumParallel() = %d, want 1", got)
	}
	if !GgmlClampNumCtxEnabled() {
		t.Error("GgmlClampNumCtxEnabled() = false, want true")
	}
	if got := MemoryReclaimThreshold(); got != 0.85 {
		t.Errorf("MemoryReclaimThreshold() = %v, want 0.85", got)
	}
}

func TestApplyServeProfile_Throughput(t *testing.T) {
	unsetServeProfileEnv(t)

	applied, err := ApplyServeProfile("throughput")
	if err != nil {
		t.Fatalf("ApplyServeProfile(\"throughput\") error: %v", err)
	}
	if applied["ZEROLLAMA_INFERENCE_PROFILE"] != InferenceProfileThroughput {
		t.Fatalf("applied ZEROLLAMA_INFERENCE_PROFILE = %q, want throughput", applied["ZEROLLAMA_INFERENCE_PROFILE"])
	}
	if applied["ZEROLLAMA_GPU_PROFILE"] != "1" {
		t.Fatalf("applied ZEROLLAMA_GPU_PROFILE = %q, want 1", applied["ZEROLLAMA_GPU_PROFILE"])
	}
}

func TestApplyServeProfile_UnknownReturnsClearError(t *testing.T) {
	unsetServeProfileEnv(t)

	applied, err := ApplyServeProfile("hyperdrive")
	if err == nil {
		t.Fatal("expected error for unknown profile, got nil")
	}
	if applied != nil {
		t.Fatalf("expected nil applied map on error, got %v", applied)
	}
	msg := err.Error()
	if !strings.Contains(msg, "hyperdrive") {
		t.Errorf("error %q should mention unknown profile name", msg)
	}
	for _, valid := range KnownServeProfiles() {
		if !strings.Contains(msg, valid) {
			t.Errorf("error %q should list valid profile %q", msg, valid)
		}
	}
}

func TestApplyServeProfile_AllProfilesPassValidateConfig(t *testing.T) {
	for _, name := range KnownServeProfiles() {
		t.Run(name, func(t *testing.T) {
			unsetServeProfileEnv(t)
			if _, err := ApplyServeProfile(name); err != nil {
				t.Fatalf("ApplyServeProfile(%q) error: %v", name, err)
			}
			for _, iss := range ValidateConfig() {
				if iss.Severity == SeverityError {
					t.Errorf("ValidateConfig() error for profile %q: %s: %s", name, iss.Key, iss.Message)
				}
			}
		})
	}
}

func TestApplyServeProfile_IntegratesWithApplyServeBackendEnv(t *testing.T) {
	unsetServeProfileEnv(t)
	t.Setenv("ZEROLLAMA_LLAMA_SERVER", "")
	t.Setenv("ZEROLLAMA_LEGACY_RUNNER", "")

	if _, err := ApplyServeProfile("agent"); err != nil {
		t.Fatalf("ApplyServeProfile(\"agent\") error: %v", err)
	}
	ApplyServeBackendEnv(ServeBackendOpts{
		GOOS:                    "linux",
		LlamaServerDiscoverable: false,
	})
	_, resolved, _ := InferenceProfileStatus()
	if resolved != InferenceProfileAgent {
		t.Fatalf("InferenceProfileStatus resolved = %q, want %q", resolved, InferenceProfileAgent)
	}
}
