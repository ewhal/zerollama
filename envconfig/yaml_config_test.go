package envconfig

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func unsetForTest(t *testing.T, keys ...string) {
	t.Helper()
	for _, k := range keys {
		prev, existed := os.LookupEnv(k)
		_ = os.Unsetenv(k)
		yamlAppliedMu.Lock()
		prevTracked, hadTracked := yamlAppliedKeys[k]
		delete(yamlAppliedKeys, k)
		yamlAppliedMu.Unlock()

		k, prev, existed, prevTracked, hadTracked := k, prev, existed, prevTracked, hadTracked
		t.Cleanup(func() {
			if existed {
				_ = os.Setenv(k, prev)
			} else {
				_ = os.Unsetenv(k)
			}
			yamlAppliedMu.Lock()
			if hadTracked {
				yamlAppliedKeys[k] = prevTracked
			} else {
				delete(yamlAppliedKeys, k)
			}
			yamlAppliedMu.Unlock()
		})
	}
}

func TestDefaultConfigPath(t *testing.T) {
	t.Run("default under home dir", func(t *testing.T) {
		unsetForTest(t, ConfigPathEnvVar)
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skipf("UserHomeDir unavailable: %v", err)
		}
		want := filepath.Join(home, ".zerollama", "config.yaml")
		if got := DefaultConfigPath(); got != want {
			t.Fatalf("DefaultConfigPath() = %q, want %q", got, want)
		}
	})

	t.Run("ZEROLLAMA_CONFIG override", func(t *testing.T) {
		custom := filepath.Join(t.TempDir(), "custom.yaml")
		t.Setenv(ConfigPathEnvVar, custom)
		if got := DefaultConfigPath(); got != custom {
			t.Fatalf("DefaultConfigPath() = %q, want %q", got, custom)
		}
	})

	t.Run("ZEROLLAMA_CONFIG tilde expansion", func(t *testing.T) {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skipf("UserHomeDir unavailable: %v", err)
		}
		t.Setenv(ConfigPathEnvVar, "~/my-zerollama.yaml")
		want := filepath.Join(home, "my-zerollama.yaml")
		if got := DefaultConfigPath(); got != want {
			t.Fatalf("DefaultConfigPath() = %q, want %q", got, want)
		}
	})
}

func TestLoadDefaultConfigFile_MissingIsNoop(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does-not-exist.yaml")
	t.Setenv(ConfigPathEnvVar, missing)

	applied, err := LoadDefaultConfigFile()
	if err != nil {
		t.Fatalf("LoadDefaultConfigFile(missing) returned error: %v", err)
	}
	if applied != nil {
		t.Fatalf("LoadDefaultConfigFile(missing) applied = %v, want nil", applied)
	}
}

func TestLoadConfigFile_SchemaAndProvenance(t *testing.T) {
	unsetForTest(t,
		ServeProfileEnvVar,
		"OLLAMA_HOST",
		"OLLAMA_MAX_QUEUE",
		"OLLAMA_FLASH_ATTENTION",
		"ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD",
		"ZEROLLAMA_MODALITY_IDLE_TTL",
		"OLLAMA_ORIGINS",
		"OLLAMA_DEBUG",
	)

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	content := `
profile: agent
env:
  OLLAMA_HOST: 127.0.0.1:11435
  OLLAMA_MAX_QUEUE: 256
  OLLAMA_FLASH_ATTENTION: true
  ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD: 0.85
  ZEROLLAMA_MODALITY_IDLE_TTL: 10m
  OLLAMA_ORIGINS:
    - http://localhost:3000
    - https://example.local
  OLLAMA_DEBUG: null
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	applied, err := LoadConfigFile(cfgPath)
	if err != nil {
		t.Fatalf("LoadConfigFile error: %v", err)
	}
	t.Cleanup(func() { UnloadConfigKeys(applied) })

	want := map[string]string{
		ServeProfileEnvVar:                   "agent",
		"OLLAMA_HOST":                        "127.0.0.1:11435",
		"OLLAMA_MAX_QUEUE":                   "256",
		"OLLAMA_FLASH_ATTENTION":             "true",
		"ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD": "0.85",
		"ZEROLLAMA_MODALITY_IDLE_TTL":        "10m",
		"OLLAMA_ORIGINS":                     "http://localhost:3000,https://example.local",
	}
	if len(applied) != len(want) {
		t.Fatalf("applied = %v (len %d), want %v (len %d)", applied, len(applied), want, len(want))
	}
	for k, wv := range want {
		if applied[k] != wv {
			t.Errorf("applied[%s] = %q, want %q", k, applied[k], wv)
		}
		if got := os.Getenv(k); got != wv {
			t.Errorf("os.Getenv(%s) = %q, want %q", k, got, wv)
		}
		if src := SourceOf(k); src != SourceYAML {
			t.Errorf("SourceOf(%s) = %q, want %q", k, src, SourceYAML)
		}
	}
	if src := SourceOf("OLLAMA_DEBUG"); src != SourceDefault {
		t.Errorf("SourceOf(OLLAMA_DEBUG) = %q, want %q", src, SourceDefault)
	}

	// Unloading reverts env and provenance back to default.
	UnloadConfigKeys(applied)
	for k := range want {
		if _, ok := os.LookupEnv(k); ok {
			t.Errorf("expected %s to be unset after UnloadConfigKeys", k)
		}
		if src := SourceOf(k); src != SourceDefault {
			t.Errorf("SourceOf(%s) after unload = %q, want %q", k, src, SourceDefault)
		}
	}
}

func TestLoadConfigFile_FlatTopLevelKeys(t *testing.T) {
	unsetForTest(t, "OLLAMA_HOST", "ZEROLLAMA_MODALITY_IDLE_TTL", "OLLAMA_MAX_QUEUE")

	cfgPath := filepath.Join(t.TempDir(), "flat.yaml")
	content := `
OLLAMA_HOST: 127.0.0.1:11436
ZEROLLAMA_MODALITY_IDLE_TTL: 15m
OLLAMA_MAX_QUEUE: 100
env:
  OLLAMA_MAX_QUEUE: 200
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	applied, err := LoadConfigFile(cfgPath)
	if err != nil {
		t.Fatalf("LoadConfigFile error: %v", err)
	}
	t.Cleanup(func() { UnloadConfigKeys(applied) })

	if got := os.Getenv("OLLAMA_HOST"); got != "127.0.0.1:11436" {
		t.Errorf("OLLAMA_HOST = %q, want 127.0.0.1:11436", got)
	}
	if got := os.Getenv("ZEROLLAMA_MODALITY_IDLE_TTL"); got != "15m" {
		t.Errorf("ZEROLLAMA_MODALITY_IDLE_TTL = %q, want 15m", got)
	}
	// Explicit env: block wins over flat top-level duplicate in the same file.
	if got := os.Getenv("OLLAMA_MAX_QUEUE"); got != "200" {
		t.Errorf("OLLAMA_MAX_QUEUE = %q, want 200", got)
	}
}

func TestLoadConfigFile_EnvPrecedenceAndMutation(t *testing.T) {
	unsetForTest(t, ServeProfileEnvVar, "OLLAMA_HOST", "OLLAMA_MAX_QUEUE")

	// Explicit process env must win over YAML.
	t.Setenv(ServeProfileEnvVar, "throughput")
	t.Setenv("OLLAMA_HOST", "0.0.0.0:11439")

	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	content := `
profile: agent
env:
  OLLAMA_HOST: 127.0.0.1:11434
  OLLAMA_MAX_QUEUE: 512
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	applied, err := LoadConfigFile(cfgPath)
	if err != nil {
		t.Fatalf("LoadConfigFile error: %v", err)
	}
	t.Cleanup(func() { UnloadConfigKeys(applied) })

	if _, ok := applied[ServeProfileEnvVar]; ok {
		t.Errorf("YAML should not have overwritten explicit %s", ServeProfileEnvVar)
	}
	if _, ok := applied["OLLAMA_HOST"]; ok {
		t.Error("YAML should not have overwritten explicit OLLAMA_HOST")
	}
	if got := os.Getenv(ServeProfileEnvVar); got != "throughput" {
		t.Errorf("%s = %q, want throughput", ServeProfileEnvVar, got)
	}
	if src := SourceOf(ServeProfileEnvVar); src != SourceEnv {
		t.Errorf("SourceOf(%s) = %q, want %q", ServeProfileEnvVar, src, SourceEnv)
	}
	if src := SourceOf("OLLAMA_HOST"); src != SourceEnv {
		t.Errorf("SourceOf(OLLAMA_HOST) = %q, want %q", src, SourceEnv)
	}
	if src := SourceOf("OLLAMA_MAX_QUEUE"); src != SourceYAML {
		t.Errorf("SourceOf(OLLAMA_MAX_QUEUE) = %q, want %q", src, SourceYAML)
	}

	// If externally mutated after YAML load, provenance switches from yaml -> env.
	if err := os.Setenv("OLLAMA_MAX_QUEUE", "999"); err != nil {
		t.Fatalf("Setenv: %v", err)
	}
	if src := SourceOf("OLLAMA_MAX_QUEUE"); src != SourceEnv {
		t.Errorf("SourceOf(OLLAMA_MAX_QUEUE) after external override = %q, want %q", src, SourceEnv)
	}
}

func TestLoadConfigFile_Errors(t *testing.T) {
	t.Run("missing file returns ErrNotExist", func(t *testing.T) {
		_, err := LoadConfigFile(filepath.Join(t.TempDir(), "missing.yaml"))
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected os.ErrNotExist, got %v", err)
		}
	})

	cases := []struct {
		name    string
		yaml    string
		wantErr string
	}{
		{
			name:    "invalid yaml syntax",
			yaml:    "env: [unclosed",
			wantErr: "parse config file",
		},
		{
			name:    "non-mapping root",
			yaml:    "- item1\n- item2\n",
			wantErr: "must be a mapping",
		},
		{
			name:    "unknown top-level key",
			yaml:    "bogus_key: 123\n",
			wantErr: "unknown top-level key",
		},
		{
			name:    "non-mapping env",
			yaml:    "env: not-a-map\n",
			wantErr: "key-value mapping",
		},
		{
			name:    "non-string profile",
			yaml:    "profile:\n  nested: true\n",
			wantErr: "must be a string",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(t.TempDir(), "bad.yaml")
			if err := os.WriteFile(p, []byte(tc.yaml), 0o600); err != nil {
				t.Fatalf("write: %v", err)
			}
			_, err := LoadConfigFile(p)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("LoadConfigFile err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestSampleConfigYAML_ParsesCleanly(t *testing.T) {
	sample := SampleConfigYAML()
	for _, token := range []string{"profile:", "env:", "OLLAMA_HOST", "ZEROLLAMA_MODALITY_IDLE_TTL"} {
		if !strings.Contains(sample, token) {
			t.Errorf("SampleConfigYAML() missing %q", token)
		}
	}

	p := filepath.Join(t.TempDir(), "sample.yaml")
	if err := os.WriteFile(p, []byte(sample), 0o600); err != nil {
		t.Fatalf("write sample: %v", err)
	}
	applied, err := LoadConfigFile(p)
	if err != nil {
		t.Fatalf("SampleConfigYAML failed to parse cleanly: %v", err)
	}
	if len(applied) != 0 {
		UnloadConfigKeys(applied)
		t.Fatalf("expected commented SampleConfigYAML to apply 0 keys, got %v", applied)
	}
}
