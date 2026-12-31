package envconfig

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func TestEffectiveConfigSortedAndProvenance(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "256")
	t.Setenv("ZEROLLAMA_L3_PROFILE", "agent")
	t.Setenv("OLLAMA_NUM_PARALLEL", "")

	entries := EffectiveConfig()
	if len(entries) == 0 {
		t.Fatal("EffectiveConfig() returned empty slice")
	}

	// Must be strictly sorted by Name.
	if !sort.SliceIsSorted(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name }) {
		t.Fatal("EffectiveConfig() entries are not sorted by Name")
	}

	byName := make(map[string]EffectiveEntry, len(entries))
	for _, e := range entries {
		byName[e.Name] = e
	}

	maxQ, ok := byName["OLLAMA_MAX_QUEUE"]
	if !ok {
		t.Fatal("OLLAMA_MAX_QUEUE missing from EffectiveConfig()")
	}
	if maxQ.Source != SourceEnv || maxQ.Value != "256" {
		t.Errorf("OLLAMA_MAX_QUEUE = %+v, want Source=%q Value=%q", maxQ, SourceEnv, "256")
	}

	l3, ok := byName["ZEROLLAMA_L3_PROFILE"]
	if !ok {
		t.Fatal("ZEROLLAMA_L3_PROFILE missing from EffectiveConfig()")
	}
	if l3.Source != SourceEnv || l3.Value != "agent" {
		t.Errorf("ZEROLLAMA_L3_PROFILE = %+v, want Source=%q Value=%q", l3, SourceEnv, "agent")
	}

	numPar, ok := byName["OLLAMA_NUM_PARALLEL"]
	if !ok {
		t.Fatal("OLLAMA_NUM_PARALLEL missing from EffectiveConfig()")
	}
	if numPar.Source != SourceDefault || numPar.Value != "1" {
		t.Errorf("OLLAMA_NUM_PARALLEL = %+v, want Source=%q Value=%q", numPar, SourceDefault, "1")
	}
}

func TestEffectiveConfigRedactsSensitiveKeys(t *testing.T) {
	t.Setenv("ELIZACLOUD_API_KEY", "sk-live-super-secret-value")
	t.Setenv("ZEROLLAMA_STORAGE_SECRET", "my-hmac-secret")
	t.Setenv("ZEROLLAMA_FLEET_ASSIGN_SECRET", "")
	t.Setenv("ZEROLLAMA_STORAGE_TLS_KEY", "/etc/ssl/private.key")

	entries := EffectiveConfig()
	byName := make(map[string]EffectiveEntry, len(entries))
	for _, e := range entries {
		byName[e.Name] = e
	}

	for _, name := range []string{"ELIZACLOUD_API_KEY", "ZEROLLAMA_STORAGE_SECRET", "ZEROLLAMA_STORAGE_TLS_KEY"} {
		e, ok := byName[name]
		if !ok {
			t.Fatalf("%s missing from EffectiveConfig()", name)
		}
		if e.Value != redactedValue {
			t.Errorf("%s Value = %q, want %q", name, e.Value, redactedValue)
		}
		if e.Source != SourceEnv {
			t.Errorf("%s Source = %q, want %q", name, e.Source, SourceEnv)
		}
	}

	// Unset secret should be empty (not leaked, not falsely marked env).
	unsetSecret := byName["ZEROLLAMA_FLEET_ASSIGN_SECRET"]
	if unsetSecret.Value != "" || unsetSecret.Source != SourceDefault {
		t.Errorf("unset ZEROLLAMA_FLEET_ASSIGN_SECRET = %+v, want empty value and default source", unsetSecret)
	}

	// Verify all four sensitive token classes are recognized.
	for _, k := range []string{"FOO_API_KEY", "AUTH_TOKEN", "MY_SECRET", "DB_PASSWORD"} {
		if !isSensitiveKey(k) {
			t.Errorf("isSensitiveKey(%q) = false, want true", k)
		}
	}
	for _, k := range []string{"OLLAMA_HOST", "OLLAMA_MODELS", "ZEROLLAMA_L3_PROFILE"} {
		if isSensitiveKey(k) {
			t.Errorf("isSensitiveKey(%q) = true, want false", k)
		}
	}
}

func TestEffectiveConfigThreeWayProvenanceAndYAMLRedaction(t *testing.T) {
	unsetForTest(t,
		ServeProfileEnvVar,
		"OLLAMA_MAX_QUEUE",
		"OLLAMA_KEEP_ALIVE",
		"OLLAMA_NUM_PARALLEL",
		"ZEROLLAMA_MODALITY_IDLE_TTL",
		"ELIZACLOUD_API_KEY",
	)
	// Explicit env wins over YAML.
	t.Setenv("OLLAMA_MAX_QUEUE", "512")

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	content := `
profile: agent
env:
  OLLAMA_MAX_QUEUE: 256
  OLLAMA_KEEP_ALIVE: 15m
  ZEROLLAMA_MODALITY_IDLE_TTL: 10m
  ELIZACLOUD_API_KEY: yaml-super-secret
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	applied, err := LoadConfigFile(cfgPath)
	if err != nil {
		t.Fatalf("LoadConfigFile: %v", err)
	}
	t.Cleanup(func() { UnloadConfigKeys(applied) })

	entries := EffectiveConfig()
	byName := make(map[string]EffectiveEntry, len(entries))
	for _, e := range entries {
		byName[e.Name] = e
	}

	checks := []struct {
		name   string
		source string
		value  string
	}{
		{"OLLAMA_MAX_QUEUE", SourceEnv, "512"},
		{ServeProfileEnvVar, SourceYAML, "agent"},
		{"OLLAMA_KEEP_ALIVE", SourceYAML, "15m0s"},
		{"ZEROLLAMA_MODALITY_IDLE_TTL", SourceYAML, "10m"},
		{"ELIZACLOUD_API_KEY", SourceYAML, redactedValue},
		{"OLLAMA_NUM_PARALLEL", SourceDefault, "1"},
	}
	for _, c := range checks {
		e, ok := byName[c.name]
		if !ok {
			t.Fatalf("%s missing from EffectiveConfig()", c.name)
		}
		if e.Source != c.source || e.Value != c.value {
			t.Errorf("%s = {Source:%q Value:%q}, want {Source:%q Value:%q}", c.name, e.Source, e.Value, c.source, c.value)
		}
	}
}

func clearValidatedEnvs(t *testing.T) {
	t.Helper()
	keys := []string{
		"OLLAMA_HOST",
		"OLLAMA_KEEP_ALIVE",
		"OLLAMA_LOAD_TIMEOUT",
		"OLLAMA_GPU_OVERHEAD",
		"OLLAMA_NUM_PARALLEL",
		"OLLAMA_MAX_LOADED_MODELS",
		"OLLAMA_MAX_QUEUE",
		"OLLAMA_CONTEXT_LENGTH",
		"OLLAMA_NEW_ENGINE",
		"OLLAMA_TRAINING",
		"OLLAMA_RUNTIME_ALL",
		"OLLAMA_VIDEO_SAMPLE_MODE",
		"OLLAMA_VIDEO_FFMPEG_TIMEOUT",
		"OLLAMA_VIDEO_FETCH_TIMEOUT",
		"OLLAMA_SGLANG_URL",
		"ZEROLLAMA_RUNTIME_URL",
		"ZEROLLAMA_RUNTIME_EMBED",
		"ZEROLLAMA_RUNTIME_EMBED_PORT",
		"ZEROLLAMA_RUNTIME",
		"ZEROLLAMA_LLAMA_SERVER",
		"ZEROLLAMA_LLAMA_CPP_BACKEND",
		"ZEROLLAMA_EDGE",
		"ZEROLLAMA_PROFILE",
		"ZEROLLAMA_L3_PROFILE",
		"ZEROLLAMA_INFERENCE_PROFILE",
		"ZEROLLAMA_THINKING_GATE",
		"ZEROLLAMA_CHAT_COMPRESSION_MODE",
		"ZEROLLAMA_VRAM_BUDGET",
		"ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD",
		"ZEROLLAMA_HOST_MEM_PRESSURE",
		"ZEROLLAMA_HOST_SWAP_PRESSURE",
		"ZEROLLAMA_RUNNER_BUSY_TIMEOUT",
		"ZEROLLAMA_LOAD_COOLDOWN",
		"ZEROLLAMA_LOAD_COOLDOWN_MAX",
		"ZEROLLAMA_SCHED_WATCHDOG_INTERVAL",
		"ZEROLLAMA_WARM_HYSTERESIS",
		"ZEROLLAMA_PIN_TTL",
		"ZEROLLAMA_ROUTER_STICKY_TTL",
		"ZEROLLAMA_REMOTE_CACHE_MAX_BYTES",
		"ZEROLLAMA_GGML_VRAM_MARGIN",
		"ZEROLLAMA_STORAGE_LISTEN",
		"ZEROLLAMA_FLEET_LISTEN",
	}
	for _, k := range keys {
		t.Setenv(k, "")
	}
}

func hasIssue(issues []ConfigIssue, severity, key, substr string) bool {
	for _, iss := range issues {
		if iss.Severity == severity && iss.Key == key && strings.Contains(iss.Message, substr) {
			return true
		}
	}
	return false
}

func TestValidateConfigCleanDefaults(t *testing.T) {
	clearValidatedEnvs(t)
	issues := ValidateConfig()
	if len(issues) != 0 {
		t.Fatalf("expected 0 issues for clean defaults, got %+v", issues)
	}
}

func TestValidateConfigInvalidHostAndPortCollision(t *testing.T) {
	t.Run("bad port", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("OLLAMA_HOST", "127.0.0.1:99999")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "OLLAMA_HOST", "invalid port") {
			t.Fatalf("expected OLLAMA_HOST port error, got %+v", issues)
		}
	})

	t.Run("bad scheme", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("OLLAMA_HOST", "ftp://127.0.0.1:11434")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "OLLAMA_HOST", "invalid scheme") {
			t.Fatalf("expected OLLAMA_HOST scheme error, got %+v", issues)
		}
	})

	t.Run("invalid runtime url", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("ZEROLLAMA_RUNTIME_URL", "not-a-url")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_RUNTIME_URL", "scheme must be http or https") {
			t.Fatalf("expected ZEROLLAMA_RUNTIME_URL error, got %+v", issues)
		}
	})

	t.Run("runtime url port collides with OLLAMA_HOST", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("OLLAMA_HOST", "0.0.0.0:8081")
		t.Setenv("ZEROLLAMA_RUNTIME_URL", "http://127.0.0.1:8081")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_RUNTIME_URL", "collides with OLLAMA_HOST") {
			t.Fatalf("expected port collision error, got %+v", issues)
		}
	})

	t.Run("embed port collides with OLLAMA_HOST", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("OLLAMA_HOST", "127.0.0.1:8081")
		t.Setenv("ZEROLLAMA_RUNTIME_EMBED", "1")
		t.Setenv("ZEROLLAMA_RUNTIME_EMBED_PORT", "8081")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_RUNTIME_EMBED_PORT", "collides with OLLAMA_HOST") {
			t.Fatalf("expected embed port collision error, got %+v", issues)
		}
	})
}

func TestValidateConfigBackendConflicts(t *testing.T) {
	t.Run("edge conflicts with llama_server=0", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("ZEROLLAMA_EDGE", "1")
		t.Setenv("ZEROLLAMA_LLAMA_SERVER", "0")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_LLAMA_SERVER", "conflicts with ZEROLLAMA_EDGE") {
			t.Fatalf("expected conflict error, got %+v", issues)
		}
	})

	t.Run("edge conflicts with runtime=1", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("ZEROLLAMA_EDGE", "1")
		t.Setenv("ZEROLLAMA_RUNTIME", "1")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_EDGE", "conflicts with Python runtime") {
			t.Fatalf("expected edge/runtime conflict error, got %+v", issues)
		}
	})

	t.Run("llama_server=1 conflicts with llama_cpp_backend=1", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("ZEROLLAMA_LLAMA_SERVER", "1")
		t.Setenv("ZEROLLAMA_LLAMA_CPP_BACKEND", "1")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityError, "ZEROLLAMA_LLAMA_SERVER", "conflicts with ZEROLLAMA_LLAMA_CPP_BACKEND") {
			t.Fatalf("expected backend conflict error, got %+v", issues)
		}
	})

	t.Run("llama_server=1 warns with runtime=1", func(t *testing.T) {
		clearValidatedEnvs(t)
		t.Setenv("ZEROLLAMA_LLAMA_SERVER", "1")
		t.Setenv("ZEROLLAMA_RUNTIME", "1")
		issues := ValidateConfig()
		if !hasIssue(issues, SeverityWarning, "ZEROLLAMA_LLAMA_SERVER", "ZEROLLAMA_RUNTIME") {
			t.Fatalf("expected llama_server+runtime warning, got %+v", issues)
		}
	})
}

func TestValidateConfigBoundsAndProfiles(t *testing.T) {
	clearValidatedEnvs(t)
	t.Setenv("ZEROLLAMA_RUNNER_BUSY_TIMEOUT", "-5s")
	t.Setenv("ZEROLLAMA_VRAM_BUDGET", "-4GiB")
	t.Setenv("OLLAMA_GPU_OVERHEAD", "-100")
	t.Setenv("ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD", "1.5")
	t.Setenv("ZEROLLAMA_L3_PROFILE", "bogus-lane")
	t.Setenv("ZEROLLAMA_INFERENCE_PROFILE", "hyperdrive")
	t.Setenv("ZEROLLAMA_PROFILE", "not-a-profile")

	issues := ValidateConfig()
	checks := []struct {
		key    string
		substr string
	}{
		{"ZEROLLAMA_RUNNER_BUSY_TIMEOUT", "negative timeout"},
		{"ZEROLLAMA_VRAM_BUDGET", "invalid vram budget"},
		{"OLLAMA_GPU_OVERHEAD", "invalid non-negative integer"},
		{"ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD", "between 0 and 1"},
		{"ZEROLLAMA_L3_PROFILE", "unknown L3 profile"},
		{"ZEROLLAMA_INFERENCE_PROFILE", "unknown inference profile"},
		{"ZEROLLAMA_PROFILE", "unknown serve profile"},
	}
	for _, c := range checks {
		if !hasIssue(issues, SeverityError, c.key, c.substr) {
			t.Errorf("missing expected error for %s (%q) in %+v", c.key, c.substr, issues)
		}
	}

	// Valid profile values should produce no profile errors.
	clearValidatedEnvs(t)
	t.Setenv("ZEROLLAMA_L3_PROFILE", "agent")
	t.Setenv("ZEROLLAMA_INFERENCE_PROFILE", "agent")
	t.Setenv("ZEROLLAMA_VRAM_BUDGET", "80%")
	t.Setenv("ZEROLLAMA_RUNNER_BUSY_TIMEOUT", "2m")
	if got := ValidateConfig(); len(got) != 0 {
		t.Errorf("expected 0 issues for valid profile/bounds, got %+v", got)
	}
}
