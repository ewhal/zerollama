package cmd

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/envconfig"
)

func TestConfigDumpTableAndJSON(t *testing.T) {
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
	})
}
