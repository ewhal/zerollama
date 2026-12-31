package cmd

import (
	"fmt"
	"log/slog"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/envconfig"
)

const serveProfileFlagName = "profile"

// registerServeProfileFlag wires --profile onto the `serve` subcommand.
func registerServeProfileFlag(serveCmd *cobra.Command) {
	usage := fmt.Sprintf(
		"Serve configuration profile (%s; defaults to $%s)",
		strings.Join(envconfig.KnownServeProfiles(), ", "),
		envconfig.ServeProfileEnvVar,
	)
	serveCmd.Flags().String(serveProfileFlagName, "", usage)
}

// resolveServeProfile returns the effective serve profile from the CLI --profile flag
// (when explicitly supplied) or the ZEROLLAMA_PROFILE environment variable.
func resolveServeProfile(cmd *cobra.Command) string {
	if cmd != nil {
		if f := cmd.Flags().Lookup(serveProfileFlagName); f != nil {
			if f.Changed {
				return strings.TrimSpace(f.Value.String())
			}
			if v := strings.TrimSpace(f.Value.String()); v != "" {
				return v
			}
		}
	}
	return envconfig.ServeProfile()
}

// applyServeProfile loads the default YAML config file (if present), then resolves
// and applies the serve profile, logging applied defaults cleanly via slog.Info at
// serve startup.
func applyServeProfile(cmd *cobra.Command) (string, map[string]string, error) {
	if yamlApplied, err := envconfig.LoadDefaultConfigFile(); err != nil {
		return "", nil, err
	} else if len(yamlApplied) > 0 {
		slog.Info("loaded config file",
			"path", envconfig.DefaultConfigPath(),
			"applied_count", len(yamlApplied),
		)
	}

	profile := resolveServeProfile(cmd)
	applied, err := envconfig.ApplyServeProfile(profile)
	if err != nil {
		return profile, nil, err
	}
	if norm := strings.ToLower(strings.TrimSpace(profile)); norm != "" {
		pairs := formatAppliedProfilePairs(applied)
		slog.Info("serve profile applied",
			"profile", norm,
			"applied_count", len(applied),
			"applied", strings.Join(pairs, ","),
		)
	}
	return profile, applied, nil
}

func formatAppliedProfilePairs(applied map[string]string) []string {
	if len(applied) == 0 {
		return nil
	}
	keys := make([]string, 0, len(applied))
	for k := range applied {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	pairs := make([]string, 0, len(keys))
	for _, k := range keys {
		pairs = append(pairs, k+"="+applied[k])
	}
	return pairs
}
