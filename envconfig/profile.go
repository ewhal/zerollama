package envconfig

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

// ServeProfileEnvVar is the environment variable fallback for `zerollama serve --profile`.
const ServeProfileEnvVar = "ZEROLLAMA_PROFILE"

// Canonical serve profile names accepted by ApplyServeProfile and `zerollama serve --profile`.
const (
	ServeProfileDefault    = "default"
	ServeProfileAgent      = "agent"
	ServeProfileLowVRAM    = "low-vram"
	ServeProfileThroughput = "throughput"
)

var knownServeProfiles = []string{
	ServeProfileDefault,
	ServeProfileAgent,
	ServeProfileLowVRAM,
	ServeProfileThroughput,
}

// serveProfilePresets maps canonical serve profile names to curated, verified envconfig
// defaults. Every key here is read by envconfig/ or runtime/runtime/env.py and passes
// ValidateConfig().
//
// Note for "agent": MultiDecode batch auto-pack (server/runtime_v1_chat_batch_multidecode.go)
// and agent session QoS (server/schedule_qos.go) are active automatically without separate
// env gates; this profile enables the opt-in L3 prefix-cache, Radix sharing, disk restore,
// compression, and multi-session caching defaults needed for megaprompt agent loops.
var serveProfilePresets = map[string]map[string]string{
	ServeProfileDefault: {},
	ServeProfileAgent: {
		"ZEROLLAMA_INFERENCE_PROFILE":   InferenceProfileAgent,
		"ZEROLLAMA_L3_PROFILE":          "agent",
		"ZEROLLAMA_LLAMA_CACHE":         "1",
		"ZEROLLAMA_LLAMA_CACHE_DISK":    "1",
		"ZEROLLAMA_RADIX_PREFIX_SHARE":  "1",
		"ZEROLLAMA_CHAT_COMPRESSION":    "1",
		"ZEROLLAMA_TOOL_AUTOCORRECT":    "1",
		"OLLAMA_MULTIUSER_CACHE":        "1",
		"ZEROLLAMA_AGENT_CACHE_RUNTIME": "1",
	},
	ServeProfileLowVRAM: {
		"ZEROLLAMA_INFERENCE_PROFILE":        InferenceProfileVRAM,
		"OLLAMA_KV_CACHE_TYPE":               "q8_0",
		"OLLAMA_FLASH_ATTENTION":             "1",
		"OLLAMA_MAX_LOADED_MODELS":           "1",
		"OLLAMA_NUM_PARALLEL":                "1",
		"ZEROLLAMA_GGML_CLAMP_NUM_CTX":       "1",
		"ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD": "0.85",
	},
	ServeProfileThroughput: {
		"ZEROLLAMA_INFERENCE_PROFILE": InferenceProfileThroughput,
		"ZEROLLAMA_GPU_PROFILE":       "1",
		"ZEROLLAMA_LLAMA_CACHE":       "1",
	},
}

// ServeProfile returns the configured ZEROLLAMA_PROFILE environment value (trimmed).
func ServeProfile() string {
	return strings.TrimSpace(Var(ServeProfileEnvVar))
}

// KnownServeProfiles returns the canonical serve profile names in display order.
func KnownServeProfiles() []string {
	out := make([]string, len(knownServeProfiles))
	copy(out, knownServeProfiles)
	return out
}

func canonicalServeProfile(name string) (string, bool) {
	norm := strings.ToLower(strings.TrimSpace(name))
	switch norm {
	case "", ServeProfileDefault:
		return ServeProfileDefault, true
	case ServeProfileAgent:
		return ServeProfileAgent, true
	case ServeProfileLowVRAM, InferenceProfileVRAM:
		return ServeProfileLowVRAM, true
	case ServeProfileThroughput:
		return ServeProfileThroughput, true
	default:
		return "", false
	}
}

// DescribeServeProfile returns a copy of the curated environment defaults for a serve profile.
// Empty string and "default" return an empty map and true; "vram" aliases "low-vram".
func DescribeServeProfile(name string) (map[string]string, bool) {
	canonical, ok := canonicalServeProfile(name)
	if !ok {
		return nil, false
	}
	preset := serveProfilePresets[canonical]
	out := make(map[string]string, len(preset))
	for k, v := range preset {
		out[k] = v
	}
	return out, true
}

// ApplyServeProfile applies curated environment defaults for the named serve profile.
//
// Each variable is set ONLY when currently unset in the process environment
// (os.LookupEnv returns false), so explicit operator environment variables always win.
// Empty string and "default" are no-ops. Unknown profile names return a descriptive error
// listing valid profiles.
func ApplyServeProfile(profile string) (applied map[string]string, err error) {
	defaults, ok := DescribeServeProfile(profile)
	if !ok {
		return nil, fmt.Errorf("unknown serve profile %q (valid profiles: %s)", profile, strings.Join(KnownServeProfiles(), ", "))
	}
	applied = make(map[string]string, len(defaults))
	if len(defaults) == 0 {
		return applied, nil
	}

	keys := make([]string, 0, len(defaults))
	for k := range defaults {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, k := range keys {
		if _, exists := os.LookupEnv(k); exists {
			continue
		}
		v := defaults[k]
		if err := os.Setenv(k, v); err != nil {
			return applied, fmt.Errorf("apply serve profile %q: set %s: %w", profile, k, err)
		}
		applied[k] = v
	}
	return applied, nil
}
