package cmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/envconfig"
)

func TestConfigDumpTableAndJSON(t *testing.T) {
	t.Setenv(envconfig.ConfigPathEnvVar, filepath.Join(t.TempDir(), "nonexistent.yaml"))
	t.Setenv("OLLAMA_MAX_QUEUE", "1024")
	t.Setenv("ELIZACLOUD_API_KEY", "secret-key-should-not-appear")

	t.Run("table output", func(t *testing.T) {
		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"dump"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config dump failed: %v", err)
		}
		got := buf.String()
		if !strings.Contains(got, "NAME") || !strings.Contains(got, "SOURCE") {
			t.Errorf("missing table headers in output:\n%s", got)
		}
		if !strings.Contains(got, "OLLAMA_MAX_QUEUE") || !strings.Contains(got, "1024") {
			t.Errorf("missing OLLAMA_MAX_QUEUE=1024 in output:\n%s", got)
		}
		if strings.Contains(got, "secret-key-should-not-appear") {
			t.Fatal("sensitive key value leaked in table output")
		}
		if !strings.Contains(got, "[REDACTED]") {
			t.Errorf("expected [REDACTED] in output:\n%s", got)
		}
	})

	t.Run("json changed-only", func(t *testing.T) {
		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"dump", "--json", "--changed-only"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config dump --json --changed-only failed: %v", err)
		}
		var entries []envconfig.EffectiveEntry
		if err := json.Unmarshal(buf.Bytes(), &entries); err != nil {
			t.Fatalf("invalid JSON output: %v\nraw:\n%s", err, buf.String())
		}
		if len(entries) == 0 {
			t.Fatal("expected at least one changed entry")
		}
		var foundQueue, foundKey bool
		for _, e := range entries {
			if e.Source != envconfig.SourceEnv {
				t.Errorf("unexpected non-env entry in --changed-only: %+v", e)
			}
			if e.Name == "OLLAMA_MAX_QUEUE" && e.Value == "1024" {
				foundQueue = true
			}
			if e.Name == "ELIZACLOUD_API_KEY" && e.Value == "[REDACTED]" {
				foundKey = true
			}
		}
		if !foundQueue {
			t.Errorf("OLLAMA_MAX_QUEUE not found in --changed-only entries: %+v", entries)
		}
		if !foundKey {
			t.Errorf("redacted ELIZACLOUD_API_KEY not found in --changed-only entries: %+v", entries)
		}
	})
}

func TestConfigValidateCLI(t *testing.T) {
	t.Run("error causes non-zero exit", func(t *testing.T) {
		t.Setenv("ZEROLLAMA_L3_PROFILE", "invalid-profile")
		var outBuf, errBuf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&outBuf)
		cmd.SetErr(&errBuf)
		cmd.SetArgs([]string{"validate"})
		err := cmd.Execute()
		if err == nil {
			t.Fatalf("expected error from config validate, got nil (output: %s)", outBuf.String())
		}
		if !strings.Contains(outBuf.String(), "[ERROR] ZEROLLAMA_L3_PROFILE") {
			t.Errorf("unexpected output:\n%s", outBuf.String())
		}
	})

	t.Run("json report on error", func(t *testing.T) {
		t.Setenv("ZEROLLAMA_VRAM_BUDGET", "-8GiB")
		var outBuf, errBuf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&outBuf)
		cmd.SetErr(&errBuf)
		cmd.SetArgs([]string{"validate", "--json"})
		err := cmd.Execute()
		if err == nil {
			t.Fatal("expected error from config validate --json")
		}
		var report configValidateReport
		if jerr := json.Unmarshal(outBuf.Bytes(), &report); jerr != nil {
			t.Fatalf("invalid JSON: %v\nraw:\n%s", jerr, outBuf.String())
		}
		if report.OK || report.Errors == 0 {
			t.Errorf("expected ok=false and errors>0, got %+v", report)
		}
	})

	t.Run("warnings exit zero", func(t *testing.T) {
		t.Setenv("OLLAMA_HOST", "")
		t.Setenv("ZEROLLAMA_RUNTIME_URL", "")
		t.Setenv("ZEROLLAMA_L3_PROFILE", "")
		t.Setenv("ZEROLLAMA_VRAM_BUDGET", "")
		t.Setenv("OLLAMA_NEW_ENGINE", "1")
		var outBuf, errBuf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&outBuf)
		cmd.SetErr(&errBuf)
		cmd.SetArgs([]string{"validate", "--json"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("expected warnings-only validate to exit zero, got %v\n%s", err, outBuf.String())
		}
		var report configValidateReport
		if jerr := json.Unmarshal(outBuf.Bytes(), &report); jerr != nil {
			t.Fatalf("invalid JSON: %v\nraw:\n%s", jerr, outBuf.String())
		}
		if !report.OK || report.Errors != 0 || report.Warnings == 0 {
			t.Errorf("expected ok=true, errors=0, warnings>0, got %+v", report)
		}
	})

	t.Run("root CLI registers config subcommand", func(t *testing.T) {
		root := NewCLI()
		c, _, err := root.Find([]string{"config", "dump"})
		if err != nil || c == nil || c.Name() != "dump" {
			t.Fatalf("expected 'config dump' subcommand on root CLI, got cmd=%v err=%v", c, err)
		}
		c, _, err = root.Find([]string{"config", "validate"})
		if err != nil || c == nil || c.Name() != "validate" {
			t.Fatalf("expected 'config validate' subcommand on root CLI, got cmd=%v err=%v", c, err)
		}
		c, _, err = root.Find([]string{"config", "init"})
		if err != nil || c == nil || c.Name() != "init" {
			t.Fatalf("expected 'config init' subcommand on root CLI, got cmd=%v err=%v", c, err)
		}
	})
}

func TestConfigInitCommand(t *testing.T) {
	t.Run("writes template and refuses overwrite without --force", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "nested", "config.yaml")

		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"init", "--path", target})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config init failed: %v", err)
		}
		if !strings.Contains(buf.String(), target) {
			t.Errorf("expected output to mention %q, got %q", target, buf.String())
		}

		data, err := os.ReadFile(target)
		if err != nil {
			t.Fatalf("read written config: %v", err)
		}
		if string(data) != envconfig.SampleConfigYAML() {
			t.Errorf("written content does not match SampleConfigYAML()")
		}

		// Modify file and ensure init without --force fails without overwriting.
		if err := os.WriteFile(target, []byte("profile: agent\n"), 0o600); err != nil {
			t.Fatalf("modify config: %v", err)
		}
		cmd = NewConfigCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"init", "--path", target})
		err = cmd.Execute()
		if err == nil || !strings.Contains(err.Error(), "--force") {
			t.Fatalf("expected error mentioning --force, got %v", err)
		}
		afterRefusal, _ := os.ReadFile(target)
		if string(afterRefusal) != "profile: agent\n" {
			t.Fatalf("existing file was modified despite refusal: %q", string(afterRefusal))
		}

		// With --force, file is overwritten with template.
		cmd = NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"init", "--path", target, "--force"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config init --force failed: %v", err)
		}
		afterForce, _ := os.ReadFile(target)
		if string(afterForce) != envconfig.SampleConfigYAML() {
			t.Errorf("expected --force to overwrite with SampleConfigYAML()")
		}
	})

	t.Run("defaults to ZEROLLAMA_CONFIG path", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "default-config.yaml")
		t.Setenv(envconfig.ConfigPathEnvVar, target)

		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"init"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config init (default path) failed: %v", err)
		}
		if _, err := os.Stat(target); err != nil {
			t.Fatalf("expected file at %s, stat err: %v", target, err)
		}
	})
}

func TestConfigDumpWithYAMLProvenance(t *testing.T) {
	unsetCmdServeProfileEnv(t)
	for _, k := range []string{"OLLAMA_KEEP_ALIVE", "ZEROLLAMA_MODALITY_IDLE_TTL"} {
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

	t.Setenv("OLLAMA_MAX_QUEUE", "777")

	cfgPath := filepath.Join(t.TempDir(), "preview.yaml")
	content := `
profile: agent
env:
  OLLAMA_MAX_QUEUE: 111
  OLLAMA_KEEP_ALIVE: 12m
  ZEROLLAMA_MODALITY_IDLE_TTL: 10m
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write yaml: %v", err)
	}

	t.Run("explicit --config with --changed-only shows env and yaml", func(t *testing.T) {
		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"dump", "--config", cfgPath, "--json", "--changed-only"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config dump --config failed: %v", err)
		}

		var entries []envconfig.EffectiveEntry
		if err := json.Unmarshal(buf.Bytes(), &entries); err != nil {
			t.Fatalf("invalid JSON: %v\nraw:\n%s", err, buf.String())
		}
		byName := make(map[string]envconfig.EffectiveEntry, len(entries))
		for _, e := range entries {
			if e.Source == envconfig.SourceDefault {
				t.Errorf("unexpected default entry in --changed-only: %+v", e)
			}
			byName[e.Name] = e
		}

		checks := []struct {
			name   string
			source string
			value  string
		}{
			{"OLLAMA_MAX_QUEUE", envconfig.SourceEnv, "777"},
			{envconfig.ServeProfileEnvVar, envconfig.SourceYAML, "agent"},
			{"OLLAMA_KEEP_ALIVE", envconfig.SourceYAML, "12m0s"},
			{"ZEROLLAMA_MODALITY_IDLE_TTL", envconfig.SourceYAML, "10m"},
		}
		for _, c := range checks {
			e, ok := byName[c.name]
			if !ok {
				t.Fatalf("%s missing from --changed-only output: %+v", c.name, entries)
			}
			if e.Source != c.source || e.Value != c.value {
				t.Errorf("%s = {Source:%q Value:%q}, want {Source:%q Value:%q}", c.name, e.Source, e.Value, c.source, c.value)
			}
		}

		// Preview must not leak YAML-loaded keys into process env after completion.
		if _, exists := os.LookupEnv(envconfig.ServeProfileEnvVar); exists {
			t.Errorf("%s leaked into process env after config dump", envconfig.ServeProfileEnvVar)
		}
	})

	t.Run("default config path auto-loaded when present", func(t *testing.T) {
		t.Setenv(envconfig.ConfigPathEnvVar, cfgPath)
		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"dump", "--json", "--changed-only"})
		if err := cmd.Execute(); err != nil {
			t.Fatalf("config dump failed: %v", err)
		}

		var entries []envconfig.EffectiveEntry
		if err := json.Unmarshal(buf.Bytes(), &entries); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
		var foundYAMLProfile bool
		for _, e := range entries {
			if e.Name == envconfig.ServeProfileEnvVar && e.Source == envconfig.SourceYAML && e.Value == "agent" {
				foundYAMLProfile = true
			}
		}
		if !foundYAMLProfile {
			t.Errorf("expected ZEROLLAMA_PROFILE=agent (source=yaml) from default config, got %+v", entries)
		}
	})

	t.Run("explicit --config missing file returns error", func(t *testing.T) {
		var buf bytes.Buffer
		cmd := NewConfigCommand()
		cmd.SilenceErrors = true
		cmd.SetOut(&buf)
		cmd.SetErr(&buf)
		cmd.SetArgs([]string{"dump", "--config", filepath.Join(t.TempDir(), "missing.yaml")})
		if err := cmd.Execute(); err == nil {
			t.Fatal("expected error for missing --config file, got nil")
		}
	})
}

func TestApplyServeProfile_LoadsYAMLConfigBeforeProfile(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "serve-config.yaml")
	content := `
profile: agent
env:
  ZEROLLAMA_CHAT_COMPRESSION: "0"
`
	if err := os.WriteFile(cfgPath, []byte(content), 0o600); err != nil {
		t.Fatalf("write yaml: %v", err)
	}

	t.Run("YAML profile and env overrides applied before profile defaults", func(t *testing.T) {
		unsetCmdServeProfileEnv(t)
		t.Setenv(envconfig.ConfigPathEnvVar, cfgPath)
		t.Cleanup(func() {
			envconfig.UnloadConfigKeys(map[string]string{
				envconfig.ServeProfileEnvVar: "agent",
				"ZEROLLAMA_CHAT_COMPRESSION": "0",
			})
		})

		c := newTestServeProfileCmd()
		profile, applied, err := applyServeProfile(c)
		if err != nil {
			t.Fatalf("applyServeProfile error: %v", err)
		}
		if profile != "agent" {
			t.Fatalf("profile = %q, want agent", profile)
		}
		if envconfig.SourceOf(envconfig.ServeProfileEnvVar) != envconfig.SourceYAML {
			t.Errorf("SourceOf(%s) = %q, want yaml", envconfig.ServeProfileEnvVar, envconfig.SourceOf(envconfig.ServeProfileEnvVar))
		}
		// Profile preset should apply L3 profile, while YAML override keeps compression at 0.
		if applied["ZEROLLAMA_L3_PROFILE"] != "agent" {
			t.Errorf("expected ZEROLLAMA_L3_PROFILE=agent applied, got %v", applied)
		}
		if got := os.Getenv("ZEROLLAMA_CHAT_COMPRESSION"); got != "0" {
			t.Errorf("YAML ZEROLLAMA_CHAT_COMPRESSION=0 was overwritten: %q", got)
		}
		if envconfig.SourceOf("ZEROLLAMA_CHAT_COMPRESSION") != envconfig.SourceYAML {
			t.Errorf("SourceOf(ZEROLLAMA_CHAT_COMPRESSION) = %q, want yaml", envconfig.SourceOf("ZEROLLAMA_CHAT_COMPRESSION"))
		}
	})

	t.Run("explicit --profile flag overrides YAML profile", func(t *testing.T) {
		unsetCmdServeProfileEnv(t)
		t.Setenv(envconfig.ConfigPathEnvVar, cfgPath)
		t.Cleanup(func() {
			envconfig.UnloadConfigKeys(map[string]string{
				envconfig.ServeProfileEnvVar: "agent",
				"ZEROLLAMA_CHAT_COMPRESSION": "0",
			})
		})

		c := newTestServeProfileCmd()
		if err := c.Flags().Set(serveProfileFlagName, "low-vram"); err != nil {
			t.Fatalf("set flag: %v", err)
		}
		profile, applied, err := applyServeProfile(c)
		if err != nil {
			t.Fatalf("applyServeProfile error: %v", err)
		}
		if profile != "low-vram" {
			t.Fatalf("profile = %q, want low-vram", profile)
		}
		if applied["OLLAMA_KV_CACHE_TYPE"] != "q8_0" {
			t.Errorf("expected low-vram preset OLLAMA_KV_CACHE_TYPE=q8_0, got %v", applied)
		}
	})

	t.Run("explicit ZEROLLAMA_PROFILE env overrides YAML profile", func(t *testing.T) {
		unsetCmdServeProfileEnv(t)
		t.Setenv(envconfig.ConfigPathEnvVar, cfgPath)
		t.Setenv(envconfig.ServeProfileEnvVar, "throughput")
		t.Cleanup(func() {
			envconfig.UnloadConfigKeys(map[string]string{
				"ZEROLLAMA_CHAT_COMPRESSION": "0",
			})
		})

		c := newTestServeProfileCmd()
		profile, applied, err := applyServeProfile(c)
		if err != nil {
			t.Fatalf("applyServeProfile error: %v", err)
		}
		if profile != "throughput" {
			t.Fatalf("profile = %q, want throughput", profile)
		}
		if applied["ZEROLLAMA_GPU_PROFILE"] != "1" {
			t.Errorf("expected throughput preset ZEROLLAMA_GPU_PROFILE=1, got %v", applied)
		}
	})
}
