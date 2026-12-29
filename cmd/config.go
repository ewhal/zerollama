package cmd

import (
	"encoding/json"
	"fmt"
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
		newConfigDumpCommand(),
		newConfigValidateCommand(),
	)
	return cmd
}

func newConfigDumpCommand() *cobra.Command {
	var jsonOut bool
	var changedOnly bool

	cmd := &cobra.Command{
		Use:   "dump",
		Short: "Print effective configuration values and their source (env or default)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			entries := envconfig.EffectiveConfig()
			if changedOnly {
				filtered := make([]envconfig.EffectiveEntry, 0, len(entries))
				for _, e := range entries {
					if e.Source == envconfig.SourceEnv {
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
	cmd.Flags().BoolVar(&changedOnly, "changed-only", false, "Only show variables explicitly set via environment")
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
