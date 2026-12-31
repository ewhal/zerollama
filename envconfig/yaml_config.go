package envconfig

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"
)

// ConfigPathEnvVar overrides the default zerollama YAML configuration file path.
const ConfigPathEnvVar = "ZEROLLAMA_CONFIG"

var (
	yamlAppliedMu   sync.RWMutex
	yamlAppliedKeys = make(map[string]string)
)

// DefaultConfigPath returns the path to the zerollama YAML configuration file.
// If ZEROLLAMA_CONFIG is set and non-empty, that path is used (expanding a
// leading "~/"); otherwise ~/.zerollama/config.yaml is returned.
func DefaultConfigPath() string {
	if raw := strings.TrimSpace(Var(ConfigPathEnvVar)); raw != "" {
		return expandLeadingTilde(raw)
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return filepath.Join(".zerollama", "config.yaml")
	}
	return filepath.Join(home, ".zerollama", "config.yaml")
}

func expandLeadingTilde(p string) string {
	if p == "~" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return home
		}
		return p
	}
	if strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

// LoadDefaultConfigFile loads the configuration file at DefaultConfigPath().
// If the file does not exist, it returns (nil, nil) cleanly.
func LoadDefaultConfigFile() (map[string]string, error) {
	path := DefaultConfigPath()
	applied, err := LoadConfigFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	return applied, nil
}

// LoadConfigFile parses a zerollama YAML configuration file and applies its
// values to the process environment for any variable not already set.
//
// Supported schema:
//
//	profile: agent
//	env:
//	  OLLAMA_HOST: 127.0.0.1:11434
//	  ZEROLLAMA_MODALITY_IDLE_TTL: 10m
//
// Top-level OLLAMA_* and ZEROLLAMA_* keys are also accepted as flat overrides.
// Explicit process environment variables (os.LookupEnv == true) always take
// precedence and are never overwritten.
func LoadConfigFile(path string) (map[string]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config file %q: %w", path, err)
	}

	desired, err := parseConfigYAML(path, data)
	if err != nil {
		return nil, err
	}

	applied := make(map[string]string, len(desired))
	if len(desired) == 0 {
		return applied, nil
	}

	keys := make([]string, 0, len(desired))
	for k := range desired {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	for _, k := range keys {
		if _, exists := os.LookupEnv(k); exists {
			continue
		}
		v := desired[k]
		if err := os.Setenv(k, v); err != nil {
			return applied, fmt.Errorf("config file %q: set %s: %w", path, k, err)
		}
		yamlAppliedMu.Lock()
		yamlAppliedKeys[k] = v
		yamlAppliedMu.Unlock()
		applied[k] = v
	}

	return applied, nil
}

func parseConfigYAML(path string, data []byte) (map[string]string, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("parse config file %q: %w", path, err)
	}
	if doc.Kind == 0 || len(doc.Content) == 0 {
		return map[string]string{}, nil
	}

	root := derefAlias(doc.Content[0])
	if root == nil || (root.Kind == yaml.ScalarNode && root.Tag == "!!null") {
		return map[string]string{}, nil
	}
	if root.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("parse config file %q: top-level YAML document must be a mapping", path)
	}

	var (
		profileVal   string
		topLevelEnv  = make(map[string]string)
		envOverrides = make(map[string]string)
	)

	for i := 0; i+1 < len(root.Content); i += 2 {
		kNode := derefAlias(root.Content[i])
		vNode := derefAlias(root.Content[i+1])
		if kNode == nil || kNode.Kind != yaml.ScalarNode {
			return nil, fmt.Errorf("parse config file %q: top-level keys must be strings", path)
		}
		key := strings.TrimSpace(kNode.Value)

		switch {
		case key == "profile":
			if vNode == nil || (vNode.Kind == yaml.ScalarNode && vNode.Tag == "!!null") {
				continue
			}
			if vNode.Kind != yaml.ScalarNode {
				return nil, fmt.Errorf("parse config file %q: \"profile\" must be a string", path)
			}
			profileVal = strings.TrimSpace(vNode.Value)

		case key == "env":
			if vNode == nil || (vNode.Kind == yaml.ScalarNode && vNode.Tag == "!!null") {
				continue
			}
			if vNode.Kind != yaml.MappingNode {
				return nil, fmt.Errorf("parse config file %q: \"env\" must be a key-value mapping", path)
			}
			for j := 0; j+1 < len(vNode.Content); j += 2 {
				ekNode := derefAlias(vNode.Content[j])
				evNode := derefAlias(vNode.Content[j+1])
				if ekNode == nil || ekNode.Kind != yaml.ScalarNode {
					return nil, fmt.Errorf("parse config file %q: env keys must be strings", path)
				}
				envKey := strings.TrimSpace(ekNode.Value)
				if envKey == "" {
					return nil, fmt.Errorf("parse config file %q: empty key in \"env\" mapping", path)
				}
				strVal, ok, err := yamlValueToString(evNode)
				if err != nil {
					return nil, fmt.Errorf("parse config file %q: env.%s: %w", path, envKey, err)
				}
				if ok {
					envOverrides[envKey] = strVal
				}
			}

		case strings.HasPrefix(key, "OLLAMA_") || strings.HasPrefix(key, "ZEROLLAMA_"):
			strVal, ok, err := yamlValueToString(vNode)
			if err != nil {
				return nil, fmt.Errorf("parse config file %q: %s: %w", path, key, err)
			}
			if ok {
				topLevelEnv[key] = strVal
			}

		default:
			return nil, fmt.Errorf("parse config file %q: unknown top-level key %q (expected \"profile\", \"env\", or OLLAMA_*/ZEROLLAMA_* variables)", path, key)
		}
	}

	desired := make(map[string]string, len(topLevelEnv)+len(envOverrides)+1)
	for k, v := range topLevelEnv {
		desired[k] = v
	}
	for k, v := range envOverrides {
		desired[k] = v
	}
	if profileVal != "" {
		if _, already := desired[ServeProfileEnvVar]; !already {
			desired[ServeProfileEnvVar] = profileVal
		}
	}
	return desired, nil
}

func derefAlias(n *yaml.Node) *yaml.Node {
	for n != nil && n.Kind == yaml.AliasNode {
		n = n.Alias
	}
	return n
}

func yamlValueToString(n *yaml.Node) (string, bool, error) {
	n = derefAlias(n)
	if n == nil {
		return "", false, nil
	}
	switch n.Kind {
	case yaml.ScalarNode:
		if n.Tag == "!!null" || n.Value == "" {
			return "", false, nil
		}
		return n.Value, true, nil
	case yaml.SequenceNode:
		parts := make([]string, 0, len(n.Content))
		for _, item := range n.Content {
			item = derefAlias(item)
			if item == nil || item.Kind != yaml.ScalarNode {
				return "", false, errors.New("sequence elements must be scalar values")
			}
			if item.Tag == "!!null" {
				continue
			}
			parts = append(parts, item.Value)
		}
		if len(parts) == 0 {
			return "", false, nil
		}
		return strings.Join(parts, ","), true, nil
	default:
		return "", false, errors.New("value must be a scalar or sequence of scalars")
	}
}

// SourceOf reports the provenance of an environment variable:
//   - SourceYAML ("yaml") if loaded from a YAML config file and the current env value still matches
//   - SourceEnv ("env") if set externally in the process environment
//   - SourceDefault ("default") if unset or empty
func SourceOf(key string) string {
	if Var(key) == "" {
		return SourceDefault
	}
	cur, exists := os.LookupEnv(key)
	if !exists {
		return SourceDefault
	}
	yamlAppliedMu.RLock()
	yamlVal, fromYAML := yamlAppliedKeys[key]
	yamlAppliedMu.RUnlock()
	if fromYAML && cur == yamlVal {
		return SourceYAML
	}
	return SourceEnv
}

// UnloadConfigKeys reverts environment variables previously applied by LoadConfigFile
// (only unsetting keys whose current env value still matches the applied value) and
// removes them from the YAML provenance tracker.
func UnloadConfigKeys(applied map[string]string) {
	if len(applied) == 0 {
		return
	}
	yamlAppliedMu.Lock()
	defer yamlAppliedMu.Unlock()
	for k, v := range applied {
		if cur, exists := os.LookupEnv(k); exists && cur == v {
			_ = os.Unsetenv(k)
		}
		if tracked, ok := yamlAppliedKeys[k]; ok && tracked == v {
			delete(yamlAppliedKeys, k)
		}
	}
}

func yamlAppliedSnapshot() map[string]string {
	yamlAppliedMu.RLock()
	defer yamlAppliedMu.RUnlock()
	if len(yamlAppliedKeys) == 0 {
		return nil
	}
	out := make(map[string]string, len(yamlAppliedKeys))
	for k, v := range yamlAppliedKeys {
		out[k] = v
	}
	return out
}

// SampleConfigYAML returns a clean, commented starter template for ~/.zerollama/config.yaml.
func SampleConfigYAML() string {
	return `# zerollama configuration file (~/.zerollama/config.yaml)
#
# Precedence (highest to lowest):
#   1. CLI flags (e.g. zerollama serve --profile ...)
#   2. Process environment variables (OLLAMA_*, ZEROLLAMA_*)
#   3. Values in this file
#   4. Built-in defaults
#
# Preview or validate your effective configuration:
#   zerollama config dump --changed-only
#   zerollama config validate

# Optional serve profile preset: default | agent | low-vram | throughput
# profile: agent

# Optional explicit environment overrides (shell env vars always take precedence).
env:
  # Listen address for the zerollama API server
  # OLLAMA_HOST: 127.0.0.1:11434

  # How long models stay loaded after the last request
  # OLLAMA_KEEP_ALIVE: 5m

  # Idle TTL before unloading auxiliary modality models (e.g. STT/TTS/vision)
  # ZEROLLAMA_MODALITY_IDLE_TTL: 10m

  # Maximum parallel requests per loaded model
  # OLLAMA_NUM_PARALLEL: 1

  # Maximum models kept loaded simultaneously
  # OLLAMA_MAX_LOADED_MODELS: 1
`
}
