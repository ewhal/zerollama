package envconfig

import (
	"fmt"
	"math"
	"net"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	SourceEnv     = "env"
	SourceYAML    = "yaml"
	SourceDefault = "default"

	SeverityError   = "error"
	SeverityWarning = "warning"

	redactedValue = "[REDACTED]"
)

// EffectiveEntry describes one resolved configuration variable along with its
// provenance ("env", "yaml", or "default") and human-readable description.
type EffectiveEntry struct {
	Name        string `json:"name"`
	Value       string `json:"value"`
	Source      string `json:"source"`
	Description string `json:"description"`
}

// ConfigIssue describes a configuration error or warning detected by ValidateConfig.
type ConfigIssue struct {
	Severity string `json:"severity"` // "error" | "warning"
	Key      string `json:"key"`
	Message  string `json:"message"`
}

var sensitiveKeyTokens = []string{"KEY", "TOKEN", "SECRET", "PASSWORD"}

// isSensitiveKey reports whether an env variable name looks like it holds
// credentials or secret material.
func isSensitiveKey(name string) bool {
	upper := strings.ToUpper(name)
	for _, tok := range sensitiveKeyTokens {
		if strings.Contains(upper, tok) {
			return true
		}
	}
	return false
}

// formatEffectiveValue renders an EnvVar.Value consistently for table/JSON output.
func formatEffectiveValue(v any) string {
	if v == nil {
		return ""
	}
	switch t := v.(type) {
	case string:
		return t
	case []string:
		return strings.Join(t, ",")
	case *url.URL:
		if t == nil {
			return ""
		}
		return t.String()
	case fmt.Stringer:
		return t.String()
	default:
		return fmt.Sprintf("%v", v)
	}
}

func envSourceForKey(name string) string {
	if src := SourceOf(name); src != SourceDefault {
		return src
	}
	if name == "ZEROLLAMA_STORAGE_SECRET" {
		return SourceOf("ZEROLLAMA_STORAGE_SECRET_FILE")
	}
	return SourceDefault
}

// EffectiveConfig returns all known configuration entries sorted by Name, with
// provenance ("env", "yaml", or "default") and sensitive values (*KEY*,
// *TOKEN*, *SECRET*, *PASSWORD*) redacted.
func EffectiveConfig() []EffectiveEntry {
	vars := AsMap()

	// Include typed profile and config-file controls managed outside AsMap() so
	// dump covers the full validated surface.
	if _, ok := vars[ServeProfileEnvVar]; !ok {
		vars[ServeProfileEnvVar] = EnvVar{
			Name:        ServeProfileEnvVar,
			Value:       ServeProfile(),
			Description: "Serve configuration profile preset (default, agent, low-vram, throughput)",
		}
	}
	if _, ok := vars[ConfigPathEnvVar]; !ok {
		vars[ConfigPathEnvVar] = EnvVar{
			Name:        ConfigPathEnvVar,
			Value:       DefaultConfigPath(),
			Description: "Path to zerollama YAML configuration file (default ~/.zerollama/config.yaml)",
		}
	}
	if _, ok := vars["ZEROLLAMA_L3_PROFILE"]; !ok {
		vars["ZEROLLAMA_L3_PROFILE"] = EnvVar{
			Name:        "ZEROLLAMA_L3_PROFILE",
			Value:       strings.TrimSpace(Var("ZEROLLAMA_L3_PROFILE")),
			Description: "L3 prefix-cache YAML profile preset (e.g. agent)",
		}
	}
	if _, ok := vars["ZEROLLAMA_INFERENCE_PROFILE"]; !ok {
		vars["ZEROLLAMA_INFERENCE_PROFILE"] = EnvVar{
			Name:        "ZEROLLAMA_INFERENCE_PROFILE",
			Value:       InferenceProfileRequested(),
			Description: "Inference workload lane (auto, throughput, agent, vram, off)",
		}
	}

	// Include any active YAML-configured keys not registered in AsMap().
	for k, v := range yamlAppliedSnapshot() {
		if _, ok := vars[k]; !ok && SourceOf(k) == SourceYAML {
			vars[k] = EnvVar{
				Name:        k,
				Value:       v,
				Description: "Configured via YAML config file",
			}
		}
	}

	entries := make([]EffectiveEntry, 0, len(vars))
	for name, ev := range vars {
		src := envSourceForKey(name)
		val := formatEffectiveValue(ev.Value)
		if isSensitiveKey(name) {
			if src == SourceEnv || src == SourceYAML || (val != "" && val != "(set/unset)") {
				val = redactedValue
			} else {
				val = ""
			}
		}
		entries = append(entries, EffectiveEntry{
			Name:        name,
			Value:       val,
			Source:      src,
			Description: ev.Description,
		})
	}

	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name < entries[j].Name
	})
	return entries
}

// ValidateConfig checks active environment configuration for malformed URLs,
// port collisions, conflicting backend/runtime flags, out-of-range numeric
// bounds/timeouts/VRAM limits, and unknown profile names.
func ValidateConfig() []ConfigIssue {
	var issues []ConfigIssue
	addErr := func(key, msg string) {
		issues = append(issues, ConfigIssue{Severity: SeverityError, Key: key, Message: msg})
	}
	addWarn := func(key, msg string) {
		issues = append(issues, ConfigIssue{Severity: SeverityWarning, Key: key, Message: msg})
	}

	// 1. OLLAMA_HOST validation
	hostValid := validateOllamaHost(addErr, addWarn)

	// 2. Runtime URL & port collision with OLLAMA_HOST
	validateRuntimeURLAndPorts(hostValid, addErr, addWarn)

	// 3. Storage & fleet listen addresses
	validateListenAddr("ZEROLLAMA_STORAGE_LISTEN", hostValid, addErr)
	validateListenAddr("ZEROLLAMA_FLEET_LISTEN", hostValid, addErr)

	// 4. Optional sidecar HTTP URLs
	for _, key := range []string{
		"OLLAMA_SGLANG_URL",
		"ZEROLLAMA_OPENAI_REMOTE_URL",
		"ZEROLLAMA_CLM_URL",
		"ZEROLLAMA_CLM_EMB_URL",
		"ZEROLLAMA_LAYA_URL",
		"ZEROLLAMA_OPENJEV_URL",
		"ZEROLLAMA_GLINER_URL",
		"ZEROLLAMA_GLINER_DECIDE_URL",
		"ZEROLLAMA_DETECT_URL",
		"ZEROLLAMA_SEGMENT_URL",
	} {
		validateOptionalHTTPURL(key, addErr)
	}

	// 5. Backend / edge / runtime conflicts & deprecations
	validateBackendConflicts(addErr, addWarn)

	// 6. Profiles & enums
	validateProfilesAndEnums(addErr)

	// 7. Numeric bounds, timeouts, and VRAM limits
	validateNumericAndTimeouts(addErr, addWarn)

	sort.Slice(issues, func(i, j int) bool {
		if issues[i].Severity != issues[j].Severity {
			// Errors before warnings.
			return issues[i].Severity == SeverityError
		}
		if issues[i].Key != issues[j].Key {
			return issues[i].Key < issues[j].Key
		}
		return issues[i].Message < issues[j].Message
	})
	return issues
}

func validateOllamaHost(addErr, addWarn func(key, msg string)) bool {
	raw := strings.TrimSpace(Var("OLLAMA_HOST"))
	if raw == "" {
		return true
	}
	if strings.ContainsAny(raw, " \t\r\n") {
		addErr("OLLAMA_HOST", fmt.Sprintf("invalid host %q: contains whitespace", raw))
		return false
	}

	rest := raw
	if scheme, after, ok := strings.Cut(raw, "://"); ok {
		switch strings.ToLower(scheme) {
		case "http", "https":
		default:
			addErr("OLLAMA_HOST", fmt.Sprintf("invalid scheme %q in %q (expected http or https)", scheme, raw))
			return false
		}
		rest = after
	}

	hostport, _, _ := strings.Cut(rest, "/")
	if hostport == "" {
		addErr("OLLAMA_HOST", fmt.Sprintf("invalid host %q: empty host", raw))
		return false
	}

	if _, portStr, err := net.SplitHostPort(hostport); err == nil {
		if portStr == "" {
			addErr("OLLAMA_HOST", fmt.Sprintf("invalid port in %q: empty port", raw))
			return false
		}
		n, err := strconv.Atoi(portStr)
		if err != nil || n < 0 || n > 65535 {
			addErr("OLLAMA_HOST", fmt.Sprintf("invalid port %q in %q (must be 1-65535)", portStr, raw))
			return false
		}
		if n == 0 {
			addWarn("OLLAMA_HOST", "port 0 binds an ephemeral port; clients using default port 11434 will not find the server")
		}
		return true
	}

	// No valid host:port split. Accept bare IPv6 (::1 or [::1]) or bare host/IPv4 without ':'.
	trimmed := strings.Trim(hostport, "[]")
	if ip := net.ParseIP(trimmed); ip != nil {
		// Reject mismatched brackets like "[::1".
		if strings.HasPrefix(hostport, "[") != strings.HasSuffix(hostport, "]") {
			addErr("OLLAMA_HOST", fmt.Sprintf("invalid host %q: mismatched IPv6 brackets", raw))
			return false
		}
		return true
	}
	if strings.Contains(hostport, ":") {
		addErr("OLLAMA_HOST", fmt.Sprintf("invalid host:port %q", raw))
		return false
	}
	if strings.ContainsAny(hostport, "@?#") {
		addErr("OLLAMA_HOST", fmt.Sprintf("invalid host %q: unexpected URL delimiter", raw))
		return false
	}
	return true
}

func validateRuntimeURLAndPorts(hostValid bool, addErr, _ func(key, msg string)) {
	var hostName, hostPort string
	if hostValid {
		u := Host()
		hostName, hostPort, _ = net.SplitHostPort(u.Host)
	}

	if raw := strings.TrimSpace(Var("ZEROLLAMA_RUNTIME_URL")); raw != "" {
		u, err := parseStrictHTTPURL(raw)
		if err != nil {
			addErr("ZEROLLAMA_RUNTIME_URL", err.Error())
		} else if hostValid && hostPort != "" {
			rtHost := u.Hostname()
			rtPort := effectiveURLPort(u)
			if rtPort == hostPort && hostsCollideLocally(hostName, rtHost) {
				addErr("ZEROLLAMA_RUNTIME_URL", fmt.Sprintf("port %s collides with OLLAMA_HOST (%s)", rtPort, Host().Host))
			}
		}
	}

	embedPortValid := true
	if raw := strings.TrimSpace(Var("ZEROLLAMA_RUNTIME_EMBED_PORT")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 1 || n > 65535 {
			addErr("ZEROLLAMA_RUNTIME_EMBED_PORT", fmt.Sprintf("invalid port %q (must be 1-65535)", raw))
			embedPortValid = false
		}
	}
	if hostValid && embedPortValid && RuntimeEmbedEnabled() {
		embedPort := strconv.Itoa(RuntimeEmbedPort())
		if embedPort == hostPort && isLocalBindHost(hostName) {
			addErr("ZEROLLAMA_RUNTIME_EMBED_PORT", fmt.Sprintf("embedded runtime port %s collides with OLLAMA_HOST (%s)", embedPort, Host().Host))
		}
	}
}

func validateListenAddr(key string, hostValid bool, addErr func(key, msg string)) {
	raw := strings.TrimSpace(Var(key))
	if raw == "" {
		return
	}
	h, portStr, err := net.SplitHostPort(raw)
	if err != nil {
		addErr(key, fmt.Sprintf("invalid listen address %q (expected host:port)", raw))
		return
	}
	n, err := strconv.Atoi(portStr)
	if err != nil || n < 1 || n > 65535 {
		addErr(key, fmt.Sprintf("invalid port %q in %q (must be 1-65535)", portStr, raw))
		return
	}
	if hostValid {
		u := Host()
		hostName, hostPort, _ := net.SplitHostPort(u.Host)
		if portStr == hostPort && hostsCollideLocally(hostName, h) {
			addErr(key, fmt.Sprintf("listen port %s collides with OLLAMA_HOST (%s)", portStr, u.Host))
		}
	}
}

func validateOptionalHTTPURL(key string, addErr func(key, msg string)) {
	raw := strings.TrimSpace(Var(key))
	if raw == "" {
		return
	}
	if _, err := parseStrictHTTPURL(raw); err != nil {
		addErr(key, err.Error())
	}
}

func parseStrictHTTPURL(raw string) (*url.URL, error) {
	if strings.ContainsAny(raw, " \t\r\n") {
		return nil, fmt.Errorf("invalid URL %q: contains whitespace", raw)
	}
	u, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid URL %q: %v", raw, err)
	}
	scheme := strings.ToLower(u.Scheme)
	if scheme != "http" && scheme != "https" {
		return nil, fmt.Errorf("invalid URL %q: scheme must be http or https", raw)
	}
	if u.Hostname() == "" {
		return nil, fmt.Errorf("invalid URL %q: missing host", raw)
	}
	if p := u.Port(); p != "" {
		n, err := strconv.Atoi(p)
		if err != nil || n < 1 || n > 65535 {
			return nil, fmt.Errorf("invalid URL %q: port %q must be 1-65535", raw, p)
		}
	}
	return u, nil
}

func effectiveURLPort(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
	}
	if strings.EqualFold(u.Scheme, "https") {
		return "443"
	}
	return "80"
}

func isLocalBindHost(h string) bool {
	h = strings.ToLower(strings.Trim(strings.TrimSpace(h), "[]"))
	if h == "" || h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && (ip.IsLoopback() || ip.IsUnspecified())
}

func hostsCollideLocally(a, b string) bool {
	if isLocalBindHost(a) && isLocalBindHost(b) {
		return true
	}
	return strings.EqualFold(strings.Trim(a, "[]"), strings.Trim(b, "[]"))
}

func validateBackendConflicts(addErr, addWarn func(key, msg string)) {
	if raw := strings.TrimSpace(Var("ZEROLLAMA_LLAMA_SERVER")); raw != "" {
		switch strings.ToLower(raw) {
		case "0", "1", "true", "false", "auto":
		default:
			addErr("ZEROLLAMA_LLAMA_SERVER", fmt.Sprintf("invalid value %q (expected 0, 1, true, false, or auto)", raw))
		}
	}

	edge := EdgeMode()
	llamaServerExplicit := LlamaServerBackendExplicit()
	llamaServerDisabled := LlamaServerBackendDisabled()
	llamaCpp := LlamaCppBackend()
	runtimeExplicitOn := RuntimeDefault()
	runtimeEmbedRaw := strings.ToLower(strings.TrimSpace(Var("ZEROLLAMA_RUNTIME_EMBED")))
	runtimeEmbedExplicitOn := runtimeEmbedRaw == "1" || runtimeEmbedRaw == "true"

	if edge && llamaServerDisabled {
		addErr("ZEROLLAMA_LLAMA_SERVER", "ZEROLLAMA_LLAMA_SERVER=0 conflicts with ZEROLLAMA_EDGE=1 (edge mode requires llama-server)")
	}
	if edge && (runtimeExplicitOn || runtimeEmbedExplicitOn || llamaCpp) {
		addErr("ZEROLLAMA_EDGE", "ZEROLLAMA_EDGE=1 conflicts with Python runtime settings (ZEROLLAMA_RUNTIME, ZEROLLAMA_RUNTIME_EMBED, or ZEROLLAMA_LLAMA_CPP_BACKEND)")
	}
	if llamaServerExplicit && llamaCpp {
		addErr("ZEROLLAMA_LLAMA_SERVER", "ZEROLLAMA_LLAMA_SERVER=1 conflicts with ZEROLLAMA_LLAMA_CPP_BACKEND=1 (choose one GGUF backend)")
	}
	if llamaServerExplicit && (runtimeExplicitOn || RuntimeProxyAll()) {
		addWarn("ZEROLLAMA_LLAMA_SERVER", "ZEROLLAMA_LLAMA_SERVER=1 is combined with ZEROLLAMA_RUNTIME=1 / OLLAMA_RUNTIME_ALL=1; GGUF routing may conflict with Python runtime")
	}

	if NewEngine() {
		addWarn("OLLAMA_NEW_ENGINE", "OLLAMA_NEW_ENGINE is deprecated and ignored for routing; use ZEROLLAMA_LLAMA_SERVER or ZEROLLAMA_EDGE")
	}
	if Var("OLLAMA_TRAINING") != "" {
		addWarn("OLLAMA_TRAINING", "OLLAMA_TRAINING is deprecated; use ZEROLLAMA_GPU_JOBS instead")
	}
}

func validateProfilesAndEnums(addErr func(key, msg string)) {
	if raw := strings.TrimSpace(Var(ServeProfileEnvVar)); raw != "" {
		if _, ok := DescribeServeProfile(raw); !ok {
			addErr(ServeProfileEnvVar, fmt.Sprintf("unknown serve profile %q (valid: %s)", raw, strings.Join(KnownServeProfiles(), ", ")))
		}
	}

	if raw := strings.TrimSpace(Var("ZEROLLAMA_L3_PROFILE")); raw != "" {
		switch strings.ToLower(raw) {
		case "agent":
		default:
			addErr("ZEROLLAMA_L3_PROFILE", fmt.Sprintf("unknown L3 profile %q (valid: agent)", raw))
		}
	}

	if raw := strings.TrimSpace(Var("ZEROLLAMA_INFERENCE_PROFILE")); raw != "" {
		switch strings.ToLower(raw) {
		case InferenceProfileAuto, InferenceProfileThroughput, InferenceProfileAgent, InferenceProfileVRAM, InferenceProfileOff, "0", "false", "no":
		default:
			addErr("ZEROLLAMA_INFERENCE_PROFILE", fmt.Sprintf("unknown inference profile %q (valid: auto, throughput, agent, vram, off)", raw))
		}
	}

	if raw := strings.TrimSpace(Var("ZEROLLAMA_THINKING_GATE")); raw != "" {
		switch strings.ToLower(raw) {
		case "deny", "strip", "default", "off", "0", "false":
		default:
			addErr("ZEROLLAMA_THINKING_GATE", fmt.Sprintf("unknown thinking gate %q (valid: deny, strip, default, off)", raw))
		}
	}

	if raw := strings.TrimSpace(Var("ZEROLLAMA_CHAT_COMPRESSION_MODE")); raw != "" {
		switch strings.ToLower(raw) {
		case "placeholder", "summary":
		default:
			addErr("ZEROLLAMA_CHAT_COMPRESSION_MODE", fmt.Sprintf("unknown chat compression mode %q (valid: placeholder, summary)", raw))
		}
	}

	if raw := strings.TrimSpace(Var("OLLAMA_VIDEO_SAMPLE_MODE")); raw != "" {
		switch strings.ToLower(raw) {
		case "fps", "stride":
		default:
			addErr("OLLAMA_VIDEO_SAMPLE_MODE", fmt.Sprintf("unknown video sample mode %q (valid: fps, stride)", raw))
		}
	}
}

func validateNumericAndTimeouts(addErr, addWarn func(key, msg string)) {
	// Durations that allow negative (meaning infinite): syntax check only.
	for _, key := range []string{"OLLAMA_KEEP_ALIVE", "OLLAMA_LOAD_TIMEOUT"} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			if _, err := parseDurationOrSeconds(raw); err != nil {
				addErr(key, fmt.Sprintf("invalid duration %q (use Go duration like 5m or integer seconds)", raw))
			}
		}
	}

	// Non-negative durations (0 disables).
	for _, key := range []string{"ZEROLLAMA_RUNNER_BUSY_TIMEOUT", "ZEROLLAMA_LOAD_COOLDOWN"} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			d, err := parseDurationOrSeconds(raw)
			if err != nil {
				addErr(key, fmt.Sprintf("invalid duration %q", raw))
			} else if d < 0 {
				addErr(key, fmt.Sprintf("negative timeout %q is not allowed (use 0 to disable)", raw))
			}
		}
	}

	// Non-negative durations that also accept "off"/"false".
	for _, key := range []string{"ZEROLLAMA_WARM_HYSTERESIS", "ZEROLLAMA_ROUTER_STICKY_TTL"} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			lower := strings.ToLower(raw)
			if lower == "off" || lower == "false" || lower == "0" {
				continue
			}
			d, err := parseDurationOrSeconds(raw)
			if err != nil {
				addErr(key, fmt.Sprintf("invalid duration %q", raw))
			} else if d < 0 {
				addErr(key, fmt.Sprintf("negative duration %q is not allowed (use 0 or off to disable)", raw))
			}
		}
	}

	// Strictly positive durations.
	for _, key := range []string{
		"ZEROLLAMA_LOAD_COOLDOWN_MAX",
		"ZEROLLAMA_PIN_TTL",
		"ZEROLLAMA_SCHED_WATCHDOG_INTERVAL",
		"ZEROLLAMA_FLEET_POLL_INTERVAL",
		"ZEROLLAMA_STORAGE_MDNS_WAIT",
		"OLLAMA_VIDEO_FFMPEG_TIMEOUT",
		"OLLAMA_VIDEO_FETCH_TIMEOUT",
		"OLLAMA_WHISPER_TIMEOUT",
		"OLLAMA_PIPER_TIMEOUT",
		"OLLAMA_KOKORO_TIMEOUT",
		"OLLAMA_TTS_TIMEOUT",
		"OLLAMA_COMFYUI_TIMEOUT",
	} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			d, err := parseDurationOrSeconds(raw)
			if err != nil {
				addErr(key, fmt.Sprintf("invalid duration %q", raw))
			} else if d <= 0 {
				addErr(key, fmt.Sprintf("timeout/interval %q must be positive", raw))
			} else if key == "ZEROLLAMA_SCHED_WATCHDOG_INTERVAL" && d < 5*time.Second {
				addWarn(key, fmt.Sprintf("value %q is below minimum 5s and will be clamped to 5s", raw))
			}
		}
	}

	// Cross-check cooldown initial vs max when both are set and valid.
	if rawInit := strings.TrimSpace(Var("ZEROLLAMA_LOAD_COOLDOWN")); rawInit != "" {
		if rawMax := strings.TrimSpace(Var("ZEROLLAMA_LOAD_COOLDOWN_MAX")); rawMax != "" {
			dInit, err1 := parseDurationOrSeconds(rawInit)
			dMax, err2 := parseDurationOrSeconds(rawMax)
			if err1 == nil && err2 == nil && dInit > 0 && dMax > 0 && dInit > dMax {
				addWarn("ZEROLLAMA_LOAD_COOLDOWN", fmt.Sprintf("initial cooldown %s exceeds ZEROLLAMA_LOAD_COOLDOWN_MAX (%s)", dInit, dMax))
			}
		}
	}

	// VRAM budget
	if raw := strings.TrimSpace(Var("ZEROLLAMA_VRAM_BUDGET")); raw != "" {
		if _, err := ParseVRAMBudget(raw); err != nil {
			addErr("ZEROLLAMA_VRAM_BUDGET", err.Error())
		}
	}

	// Unsigned integer limits
	for _, key := range []string{
		"OLLAMA_GPU_OVERHEAD",
		"OLLAMA_NUM_PARALLEL",
		"OLLAMA_MAX_LOADED_MODELS",
		"OLLAMA_MAX_QUEUE",
		"OLLAMA_CONTEXT_LENGTH",
		"ZEROLLAMA_REMOTE_CACHE_MAX_BYTES",
	} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			n, err := strconv.ParseUint(raw, 10, 64)
			if err != nil {
				addErr(key, fmt.Sprintf("invalid non-negative integer %q", raw))
			} else if key == "OLLAMA_NUM_PARALLEL" && n == 0 {
				addWarn(key, "OLLAMA_NUM_PARALLEL=0 may disable parallel slots; expected >= 1")
			}
		}
	}

	// Ratio [0, 1]
	if raw := strings.TrimSpace(Var("ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD")); raw != "" {
		f, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f < 0 || f > 1 {
			addErr("ZEROLLAMA_MEMORY_RECLAIM_THRESHOLD", fmt.Sprintf("invalid ratio %q (must be between 0 and 1)", raw))
		}
	}

	// Ratios (0, 1]
	for _, key := range []string{"ZEROLLAMA_HOST_MEM_PRESSURE", "ZEROLLAMA_HOST_SWAP_PRESSURE"} {
		if raw := strings.TrimSpace(Var(key)); raw != "" {
			f, err := strconv.ParseFloat(raw, 64)
			if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f <= 0 || f > 1 {
				addErr(key, fmt.Sprintf("invalid ratio %q (must be in (0, 1])", raw))
			}
		}
	}

	// Positive float
	if raw := strings.TrimSpace(Var("ZEROLLAMA_GGML_VRAM_MARGIN")); raw != "" {
		f, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f <= 0 {
			addErr("ZEROLLAMA_GGML_VRAM_MARGIN", fmt.Sprintf("invalid multiplier %q (must be > 0)", raw))
		}
	}
}

func parseDurationOrSeconds(raw string) (time.Duration, error) {
	if d, err := time.ParseDuration(raw); err == nil {
		return d, nil
	}
	if n, err := strconv.ParseInt(raw, 10, 64); err == nil {
		return time.Duration(n) * time.Second, nil
	}
	return 0, fmt.Errorf("invalid duration %q", raw)
}
