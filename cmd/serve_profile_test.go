package cmd

import (
	"bytes"
	"log/slog"
	"os"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/envconfig"
)

func unsetCmdServeProfileEnv(t *testing.T) {
	t.Helper()
	keys := map[string]struct{}{
		envconfig.ServeProfileEnvVar: {},
	}
	for _, p := range envconfig.KnownServeProfiles() {
		desc, _ := envconfig.DescribeServeProfile(p)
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

func newTestServeProfileCmd() *cobra.Command {
	c := &cobra.Command{Use: "serve"}
	registerServeProfileFlag(c)
	return c
}

func TestServeCommandRegistersProfileFlag(t *testing.T) {
	root := NewCLI()
	var serveCmd *cobra.Command
	for _, c := range root.Commands() {
		if c.Name() == "serve" {
			serveCmd = c
			break
		}
	}
	if serveCmd == nil {
		t.Fatal("serve subcommand not registered on root CLI")
	}
	f := serveCmd.Flags().Lookup(serveProfileFlagName)
	if f == nil {
		t.Fatal("serve command missing --profile flag")
	}
	if !strings.Contains(f.Usage, "agent") || !strings.Contains(f.Usage, envconfig.ServeProfileEnvVar) {
		t.Errorf("unexpected --profile usage: %q", f.Usage)
	}
}

func TestResolveServeProfilePrecedence(t *testing.T) {
	unsetCmdServeProfileEnv(t)

	// 1. Neither flag nor env set -> empty.
	c := newTestServeProfileCmd()
	if got := resolveServeProfile(c); got != "" {
		t.Fatalf("resolveServeProfile(unset) = %q, want empty", got)
	}

	// 2. ZEROLLAMA_PROFILE env var used when flag unset.
	t.Setenv(envconfig.ServeProfileEnvVar, "agent")
	c = newTestServeProfileCmd()
	if got := resolveServeProfile(c); got != "agent" {
		t.Fatalf("resolveServeProfile(env=agent) = %q, want agent", got)
	}

	// 3. Explicit --profile flag overrides ZEROLLAMA_PROFILE.
	c = newTestServeProfileCmd()
	if err := c.Flags().Set(serveProfileFlagName, "low-vram"); err != nil {
		t.Fatalf("set flag: %v", err)
	}
	if got := resolveServeProfile(c); got != "low-vram" {
		t.Fatalf("resolveServeProfile(flag=low-vram, env=agent) = %q, want low-vram", got)
	}

	// 4. Explicit --profile default overrides ZEROLLAMA_PROFILE=agent.
	c = newTestServeProfileCmd()
	if err := c.Flags().Set(serveProfileFlagName, "default"); err != nil {
		t.Fatalf("set flag: %v", err)
	}
	if got := resolveServeProfile(c); got != "default" {
		t.Fatalf("resolveServeProfile(flag=default, env=agent) = %q, want default", got)
	}
}

func TestApplyServeProfile_FlagAndSlogLogging(t *testing.T) {
	unsetCmdServeProfileEnv(t)

	var logBuf bytes.Buffer
	prevLogger := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelInfo})))
	t.Cleanup(func() { slog.SetDefault(prevLogger) })

	// Operator explicitly pins ZEROLLAMA_CHAT_COMPRESSION=0; profile must respect it.
	t.Setenv("ZEROLLAMA_CHAT_COMPRESSION", "0")

	c := newTestServeProfileCmd()
	if err := c.Flags().Set(serveProfileFlagName, "agent"); err != nil {
		t.Fatalf("set flag: %v", err)
	}

	profile, applied, err := applyServeProfile(c)
	if err != nil {
		t.Fatalf("applyServeProfile error: %v", err)
	}
	if profile != "agent" {
		t.Fatalf("profile = %q, want agent", profile)
	}
	if got := os.Getenv("ZEROLLAMA_L3_PROFILE"); got != "agent" {
		t.Fatalf("ZEROLLAMA_L3_PROFILE = %q, want agent", got)
	}
	if got := os.Getenv("ZEROLLAMA_CHAT_COMPRESSION"); got != "0" {
		t.Fatalf("explicit ZEROLLAMA_CHAT_COMPRESSION overwritten: %q", got)
	}
	if _, ok := applied["ZEROLLAMA_CHAT_COMPRESSION"]; ok {
		t.Error("ZEROLLAMA_CHAT_COMPRESSION should not be reported as applied")
	}

	logged := logBuf.String()
	if !strings.Contains(logged, "serve profile applied") {
		t.Errorf("expected slog info message, got: %q", logged)
	}
	if !strings.Contains(logged, "profile=agent") {
		t.Errorf("expected profile=agent in log, got: %q", logged)
	}
	if !strings.Contains(logged, "ZEROLLAMA_L3_PROFILE=agent") {
		t.Errorf("expected ZEROLLAMA_L3_PROFILE=agent in log, got: %q", logged)
	}
}

func TestApplyServeProfile_FromEnvFallback(t *testing.T) {
	unsetCmdServeProfileEnv(t)
	t.Setenv(envconfig.ServeProfileEnvVar, "agent")

	c := newTestServeProfileCmd()
	profile, applied, err := applyServeProfile(c)
	if err != nil {
		t.Fatalf("applyServeProfile(env=agent) error: %v", err)
	}
	if profile != "agent" {
		t.Fatalf("profile = %q, want agent", profile)
	}
	if applied["ZEROLLAMA_L3_PROFILE"] != "agent" {
		t.Fatalf("ZEROLLAMA_L3_PROFILE not applied: %v", applied)
	}
}

func TestRunServerRejectsUnknownServeProfile(t *testing.T) {
	unsetCmdServeProfileEnv(t)

	root := NewCLI()
	root.SetArgs([]string{"serve", "--profile", "does-not-exist"})
	err := root.Execute()
	if err == nil {
		t.Fatal("expected error for unknown --profile, got nil")
	}
	if !strings.Contains(err.Error(), "does-not-exist") || !strings.Contains(err.Error(), "agent") {
		t.Fatalf("unexpected error: %v", err)
	}
}
