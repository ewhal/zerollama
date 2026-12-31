package cmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/envconfig"
)

type configValidateReport struct {
	OK       bool                    `json:"ok"`
	Errors   int                     `json:"errors"`
	Warnings int                     `json:"warnings"`
	Issues   []envconfig.ConfigIssue `json:"issues"`
}

// NewConfigCommand registers configuration inspection and validation subcommands.
func NewConfigCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:          "config",
		Short:        "Inspect and validate effective zerollama configuration",
		SilenceUsage: true,
	}
	cmd.AddCommand(
		newConfigInitCommand(),
		newConfigDumpCommand(),
		newConfigValidateCommand(),
	)
	return cmd
}

func newConfigInitCommand() *cobra.Command {
	var targetPath string
	var force bool

	cmd := &cobra.Command{
		Use:   "init",
		Short: "Create a starter zerollama YAML configuration file",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			path := strings.TrimSpace(targetPath)
			if path == "" {
				path = envconfig.DefaultConfigPath()
			} else if strings.HasPrefix(path, "~/") {
				if home, err := os.UserHomeDir(); err == nil && home != "" {
					path = filepath.Join(home, path[2:])
				}
			}

			if _, err := os.Stat(path); err == nil {
				if !force {
					return fmt.Errorf("config file %q already exists (use --force to overwrite)", path)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("stat config file %q: %w", path, err)
			}

			if dir := filepath.Dir(path); dir != "" && dir != "." {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					return fmt.Errorf("create config directory %q: %w", dir, err)
				}
			}

			if err := os.WriteFile(path, []byte(envconfig.SampleConfigYAML()), 0o600); err != nil {
				return fmt.Errorf("write config file %q: %w", path, err)
			}

			fmt.Fprintf(cmd.OutOrStdout(), "wrote config template to %s\n", path)
			return nil
		},
	}

	cmd.Flags().StringVar(&targetPath, "path", "", "Destination path for the YAML config file (defaults to ~/.zerollama/config.yaml or $ZEROLLAMA_CONFIG)")
	cmd.Flags().BoolVar(&force, "force", false, "Overwrite an existing config file")
	return cmd
}

func newConfigDumpCommand() *cobra.Command {
	var jsonOut bool
	var changedOnly bool
	var configPath string

	cmd := &cobra.Command{
		Use:   "dump",
		Short: "Print effective configuration values and their source (env, yaml, or default)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			var (
				applied map[string]string
				err     error
			)
			if p := strings.TrimSpace(configPath); p != "" {
				applied, err = envconfig.LoadConfigFile(p)
			} else {
				applied, err = envconfig.LoadDefaultConfigFile()
			}
			if err != nil {
				return err
			}
			defer envconfig.UnloadConfigKeys(applied)

			entries := envconfig.EffectiveConfig()
			if changedOnly {
				filtered := make([]envconfig.EffectiveEntry, 0, len(entries))
				for _, e := range entries {
					if e.Source == envconfig.SourceEnv || e.Source == envconfig.SourceYAML {
						filtered = append(filtered, e)
					}
				}
				entries = filtered
			}

			out := cmd.OutOrStdout()
			if jsonOut {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				return enc.Encode(entries)
			}

			tw := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
			fmt.Fprintln(tw, "NAME\tSOURCE\tVALUE\tDESCRIPTION")
			for _, e := range entries {
				fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n", e.Name, e.Source, e.Value, e.Description)
			}
			return tw.Flush()
		},
	}

	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print effective configuration as JSON")
	cmd.Flags().BoolVar(&changedOnly, "changed-only", false, "Only show variables explicitly set via environment or YAML config")
	cmd.Flags().StringVar(&configPath, "config", "", "Path to YAML configuration file to preview (defaults to ~/.zerollama/config.yaml if present)")
	return cmd
}

func newConfigValidateCommand() *cobra.Command {
	var jsonOut bool

	cmd := &cobra.Command{
		Use:   "validate",
		Short: "Validate active zerollama environment configuration",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			issues := envconfig.ValidateConfig()
			if issues == nil {
				issues = []envconfig.ConfigIssue{}
			}
			var errCount, warnCount int
			for _, iss := range issues {
				switch iss.Severity {
				case envconfig.SeverityError:
					errCount++
				case envconfig.SeverityWarning:
					warnCount++
				}
			}

			report := configValidateReport{
				OK:       errCount == 0,
				Errors:   errCount,
				Warnings: warnCount,
				Issues:   issues,
			}

			out := cmd.OutOrStdout()
			if jsonOut {
				enc := json.NewEncoder(out)
				enc.SetIndent("", "  ")
				if err := enc.Encode(report); err != nil {
					return err
				}
			} else if len(issues) == 0 {
				fmt.Fprintln(out, "configuration valid (0 errors, 0 warnings)")
			} else {
				for _, iss := range issues {
					tag := strings.ToUpper(iss.Severity)
					fmt.Fprintf(out, "[%s] %s: %s\n", tag, iss.Key, iss.Message)
				}
				fmt.Fprintf(out, "\n%d error(s), %d warning(s)\n", errCount, warnCount)
			}

			if errCount > 0 {
				return fmt.Errorf("config validation failed: %d error(s), %d warning(s)", errCount, warnCount)
			}
			return nil
		},
	}

	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print validation report as JSON")
	return cmd
}
