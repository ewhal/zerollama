package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/sleepsteer"
)

// NewSleepCommand registers Neural Sleep Steering CLI subcommands under `zerollama sleep`.
func NewSleepCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:          "sleep",
		Short:        "Neural Sleep Steering fast-memory consolidation commands",
		SilenceUsage: true,
	}
	cmd.AddCommand(newSleepSteerCommand())
	return cmd
}

func newSleepSteerCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:          "steer",
		Short:        "Consolidate, assess, activate, roll back, and reset steering profiles",
		SilenceUsage: true,
	}
	cmd.AddCommand(
		newSleepSteerConsolidateCommand(),
		newSleepSteerStatusCommand(),
		newSleepSteerActivateCommand(),
		newSleepSteerRollbackCommand(),
		newSleepSteerResetCommand(),
	)
	return cmd
}

type sleepSteerProbe struct {
	Name           string   `json:"name"`
	Prompt         string   `json:"prompt"`
	ExpectContains []string `json:"expect_contains,omitempty"`
	ForbidContains []string `json:"forbid_contains,omitempty"`
	MaxChars       int      `json:"max_chars,omitempty"`
	MinChars       int      `json:"min_chars,omitempty"`
	HeldOut        bool     `json:"held_out,omitempty"`
}

type sleepSteerConsolidateOutput struct {
	Cycle     *sleepsteer.Cycle         `json:"cycle"`
	Activated bool                      `json:"activated"`
	Active    *sleepsteer.ActiveProfile `json:"active,omitempty"`
}

type sleepSteerStatusOutput struct {
	Namespace string                      `json:"namespace,omitempty"`
	Active    *sleepsteer.ActiveProfile   `json:"active,omitempty"`
	Profiles  []*sleepsteer.ActiveProfile `json:"profiles"`
	Cycles    []*sleepsteer.Cycle         `json:"cycles,omitempty"`
}

type sleepSteerListCyclesResponse struct {
	Namespace string              `json:"namespace"`
	Cycles    []*sleepsteer.Cycle `json:"cycles"`
}

type sleepSteerActiveResponse struct {
	Namespace string                      `json:"namespace,omitempty"`
	Active    *sleepsteer.ActiveProfile   `json:"active,omitempty"`
	Profiles  []*sleepsteer.ActiveProfile `json:"profiles"`
}

type sleepSteerAssessRequest struct {
	Namespace       string                     `json:"namespace,omitempty"`
	TargetProbes    []sleepsteer.ProbeScore    `json:"target_probes"`
	RetentionProbes []sleepsteer.ProbeScore    `json:"retention_probes,omitempty"`
	Gate            *sleepsteer.AssessmentGate `json:"gate,omitempty"`
}

type sleepSteerClient struct {
	baseURL    *url.URL
	httpClient *http.Client
}

func newSleepSteerClient() *sleepSteerClient {
	return &sleepSteerClient{
		baseURL:    envconfig.ConnectableHost(),
		httpClient: http.DefaultClient,
	}
}

func (c *sleepSteerClient) endpoint(path string, query url.Values) string {
	u := *c.baseURL
	u.Path = strings.TrimRight(u.Path, "/") + path
	u.RawPath = ""
	if len(query) > 0 {
		u.RawQuery = query.Encode()
	} else {
		u.RawQuery = ""
	}
	return u.String()
}

func (c *sleepSteerClient) doJSON(ctx context.Context, method, path string, query url.Values, reqBody any, dst any) (int, []byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	var bodyReader io.Reader
	if reqBody != nil {
		b, err := json.Marshal(reqBody)
		if err != nil {
			return 0, nil, err
		}
		bodyReader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.endpoint(path, query), bodyReader)
	if err != nil {
		return 0, nil, err
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return 0, nil, fmt.Errorf("%s %s: %w", method, path, err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return resp.StatusCode, nil, fmt.Errorf("read %s %s response: %w", method, path, err)
	}
	if resp.StatusCode >= 400 {
		return resp.StatusCode, raw, fmt.Errorf("%s %s: %s", method, path, extractAPIError(raw, resp.Status))
	}
	if dst != nil && len(bytes.TrimSpace(raw)) > 0 {
		if err := json.Unmarshal(raw, dst); err != nil {
			return resp.StatusCode, raw, fmt.Errorf("decode %s %s response: %w", method, path, err)
		}
	}
	return resp.StatusCode, raw, nil
}

func (c *sleepSteerClient) generateText(ctx context.Context, model, prompt string, options map[string]any) (string, error) {
	stream := false
	reqBody := map[string]any{
		"model":   model,
		"prompt":  prompt,
		"stream":  stream,
		"options": options,
	}
	var resp struct {
		Response string `json:"response"`
		Error    string `json:"error,omitempty"`
	}
	if _, _, err := c.doJSON(ctx, http.MethodPost, "/api/generate", nil, reqBody, &resp); err != nil {
		return "", err
	}
	if resp.Error != "" {
		return "", fmt.Errorf("generate error: %s", resp.Error)
	}
	return resp.Response, nil
}

func (c *sleepSteerClient) createCycle(ctx context.Context, req sleepsteer.CreateCycleRequest) (*sleepsteer.Cycle, error) {
	var out sleepsteer.Cycle
	if _, _, err := c.doJSON(ctx, http.MethodPost, "/api/sleep/steer/cycles", nil, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *sleepSteerClient) listCycles(ctx context.Context, namespace, model, status string) (*sleepSteerListCyclesResponse, error) {
	q := url.Values{}
	if strings.TrimSpace(namespace) != "" {
		q.Set("namespace", strings.TrimSpace(namespace))
	}
	if strings.TrimSpace(model) != "" {
		q.Set("model", strings.TrimSpace(model))
	}
	if strings.TrimSpace(status) != "" {
		q.Set("status", strings.TrimSpace(status))
	}
	var out sleepSteerListCyclesResponse
	if _, _, err := c.doJSON(ctx, http.MethodGet, "/api/sleep/steer/cycles", q, nil, &out); err != nil {
		return nil, err
	}
	if out.Cycles == nil {
		out.Cycles = []*sleepsteer.Cycle{}
	}
	return &out, nil
}

func (c *sleepSteerClient) assessCycle(ctx context.Context, cycleID string, req sleepSteerAssessRequest) (*sleepsteer.Cycle, error) {
	var out sleepsteer.Cycle
	path := fmt.Sprintf("/api/sleep/steer/cycles/%s/assess", url.PathEscape(cycleID))
	if _, _, err := c.doJSON(ctx, http.MethodPost, path, nil, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *sleepSteerClient) activateCycle(ctx context.Context, cycleID, namespace string, force bool) (*sleepsteer.ActiveProfile, error) {
	var out sleepsteer.ActiveProfile
	path := fmt.Sprintf("/api/sleep/steer/cycles/%s/activate", url.PathEscape(cycleID))
	body := map[string]any{
		"namespace": namespace,
		"force":     force,
	}
	if _, _, err := c.doJSON(ctx, http.MethodPost, path, nil, body, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *sleepSteerClient) rollback(ctx context.Context, namespace string) (*sleepsteer.ActiveProfile, error) {
	var out sleepsteer.ActiveProfile
	body := map[string]any{
		"namespace": namespace,
	}
	if _, _, err := c.doJSON(ctx, http.MethodPost, "/api/sleep/steer/rollback", nil, body, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *sleepSteerClient) reset(ctx context.Context, namespace, reason string) (*sleepsteer.ActiveProfile, error) {
	var out sleepsteer.ActiveProfile
	body := map[string]any{
		"namespace": namespace,
	}
	if strings.TrimSpace(reason) != "" {
		body["reason"] = strings.TrimSpace(reason)
	}
	if _, _, err := c.doJSON(ctx, http.MethodPost, "/api/sleep/steer/reset", nil, body, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func (c *sleepSteerClient) active(ctx context.Context, namespace string) (*sleepSteerActiveResponse, error) {
	q := url.Values{}
	if strings.TrimSpace(namespace) != "" {
		q.Set("namespace", strings.TrimSpace(namespace))
	}
	var out sleepSteerActiveResponse
	if _, _, err := c.doJSON(ctx, http.MethodGet, "/api/sleep/steer/active", q, nil, &out); err != nil {
		return nil, err
	}
	if out.Profiles == nil {
		out.Profiles = []*sleepsteer.ActiveProfile{}
	}
	return &out, nil
}

func (c *sleepSteerClient) discoverNeurons(ctx context.Context, model string, topK int, mode string, dose float32, doseUnit string) ([]api.NeuronPushRequest, error) {
	path := fmt.Sprintf("/api/atlas/%s/discover", url.PathEscape(model))
	status, raw, err := c.doJSON(ctx, http.MethodGet, path, nil, nil, nil)
	if err != nil {
		return nil, fmt.Errorf(
			"could not discover candidate neurons for %q (%v); pass --neuron (e.g. --neuron L9.N7601:0.35) or start serve with ZEROLLAMA_NEURON_OBSERVE=1",
			model, err,
		)
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf(
			"discover returned HTTP %d for %q; pass --neuron (e.g. --neuron L9.N7601:0.35) or start serve with ZEROLLAMA_NEURON_OBSERVE=1",
			status, model,
		)
	}
	neurons, err := parseDiscoverChannels(raw, topK, mode, dose, doseUnit)
	if err != nil {
		return nil, fmt.Errorf(
			"could not parse discovered channels for %q (%v); pass --neuron (e.g. --neuron L9.N7601:0.35) or start serve with ZEROLLAMA_NEURON_OBSERVE=1",
			model, err,
		)
	}
	if len(neurons) == 0 {
		return nil, fmt.Errorf(
			"no candidate neurons discovered for %q; pass --neuron (e.g. --neuron L9.N7601:0.35) or enable ZEROLLAMA_NEURON_OBSERVE=1 and warm the model",
			model,
		)
	}
	return neurons, nil
}

type discoverChannelItem struct {
	ID       string   `json:"id,omitempty"`
	Layer    *int     `json:"layer,omitempty"`
	Expert   *int     `json:"expert,omitempty"`
	N        *int     `json:"n,omitempty"`
	Channel  *int     `json:"channel,omitempty"`
	Index    *int     `json:"index,omitempty"`
	StdRatio float64  `json:"std_ratio,omitempty"`
	Std      float64  `json:"std,omitempty"`
	Score    float64  `json:"score,omitempty"`
	Dose     *float32 `json:"dose,omitempty"`
}

type discoverGroupItem struct {
	Layer    *int                  `json:"layer,omitempty"`
	Phase    string                `json:"phase,omitempty"`
	Outliers []discoverChannelItem `json:"outliers,omitempty"`
	Channels []discoverChannelItem `json:"channels,omitempty"`
}

type discoverPayload struct {
	Channels []discoverChannelItem `json:"channels,omitempty"`
	Outliers []discoverChannelItem `json:"outliers,omitempty"`
	Layers   []discoverGroupItem   `json:"layers,omitempty"`
	Groups   []discoverGroupItem   `json:"groups,omitempty"`
}

func parseDiscoverChannels(raw []byte, topK int, mode string, dose float32, doseUnit string) ([]api.NeuronPushRequest, error) {
	if topK <= 0 {
		return nil, fmt.Errorf("top-k must be positive")
	}
	if topK > api.MaxNeuronPushes {
		topK = api.MaxNeuronPushes
	}
	normMode, normUnit, err := normalizeCLIModeUnit(mode, doseUnit)
	if err != nil {
		return nil, err
	}
	if math.IsNaN(float64(dose)) || math.IsInf(float64(dose), 0) {
		return nil, fmt.Errorf("dose must be finite")
	}

	var payload discoverPayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		return nil, err
	}

	type candidate struct {
		layer  int
		expert *int
		n      int
		id     string
		rank   float64
		order  int
		dose   float32
	}

	var cands []candidate
	order := 0
	addItem := func(defaultLayer *int, item discoverChannelItem) {
		var (
			layer  int
			expert *int
			n      int
			ok     bool
		)
		if strings.TrimSpace(item.ID) != "" {
			if l, e, idx, err := api.ParseNeuronAddress(item.ID); err == nil {
				layer, expert, n, ok = l, e, idx, true
			}
		}
		if !ok {
			lPtr := item.Layer
			if lPtr == nil {
				lPtr = defaultLayer
			}
			nPtr := item.N
			if nPtr == nil {
				nPtr = item.Channel
			}
			if nPtr == nil {
				nPtr = item.Index
			}
			if lPtr != nil && nPtr != nil && *lPtr >= 0 && *nPtr >= 0 {
				layer = *lPtr
				n = *nPtr
				if item.Expert != nil {
					e := *item.Expert
					expert = &e
				}
				ok = true
			}
		}
		if !ok {
			return
		}
		rank := item.Score
		if rank == 0 {
			if item.StdRatio > 0 {
				rank = item.StdRatio
			} else {
				rank = item.Std
			}
		}
		d := dose
		if item.Dose != nil && !math.IsNaN(float64(*item.Dose)) && !math.IsInf(float64(*item.Dose), 0) {
			d = *item.Dose
		}
		cands = append(cands, candidate{
			layer:  layer,
			expert: expert,
			n:      n,
			id:     api.FormatNeuronAddress(layer, expert, n),
			rank:   rank,
			order:  order,
			dose:   d,
		})
		order++
	}

	for _, item := range payload.Channels {
		addItem(nil, item)
	}
	for _, item := range payload.Outliers {
		addItem(nil, item)
	}
	for _, grp := range payload.Layers {
		for _, item := range grp.Outliers {
			addItem(grp.Layer, item)
		}
		for _, item := range grp.Channels {
			addItem(grp.Layer, item)
		}
	}
	for _, grp := range payload.Groups {
		for _, item := range grp.Outliers {
			addItem(grp.Layer, item)
		}
		for _, item := range grp.Channels {
			addItem(grp.Layer, item)
		}
	}

	if len(cands) == 0 {
		return nil, nil
	}

	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].rank != cands[j].rank {
			return cands[i].rank > cands[j].rank
		}
		return cands[i].order < cands[j].order
	})

	seen := make(map[string]struct{}, len(cands))
	out := make([]api.NeuronPushRequest, 0, topK)
	for _, cand := range cands {
		if _, dup := seen[cand.id]; dup {
			continue
		}
		seen[cand.id] = struct{}{}
		l := cand.layer
		n := cand.n
		d := cand.dose
		var exp *int
		if cand.expert != nil {
			e := *cand.expert
			exp = &e
		}
		req := api.NeuronPushRequest{
			ID:       cand.id,
			Layer:    &l,
			Expert:   exp,
			N:        &n,
			Mode:     normMode,
			Dose:     &d,
			DoseUnit: normUnit,
		}
		out = append(out, req)
		if len(out) >= topK {
			break
		}
	}
	return out, nil
}

func normalizeCLIModeUnit(mode, doseUnit string) (string, string, error) {
	m := strings.TrimSpace(strings.ToLower(mode))
	switch m {
	case "", api.NeuronModeAdd:
		m = api.NeuronModeAdd
	case api.NeuronModeMul:
		return api.NeuronModeMul, "", nil
	default:
		return "", "", fmt.Errorf("unsupported mode %q (use add or mul)", mode)
	}

	u := strings.TrimSpace(strings.ToLower(doseUnit))
	switch u {
	case "", api.DoseUnitLength:
		u = api.DoseUnitLength
	case api.DoseUnitResidual:
		// ok
	default:
		return "", "", fmt.Errorf("unsupported dose_unit %q (use length or residual)", doseUnit)
	}
	return m, u, nil
}

// parseSleepSteerNeuronSpecs parses repeatable --neuron specifications into api.NeuronPushRequest entries.
// Supported forms:
//   - L9.N7601                (uses defaultMode, defaultDose, doseUnit)
//   - L9.N7601:0.35           (mode=add, dose=0.35, dose_unit=doseUnit)
//   - L9.E3.N12:-0.25         (MoE expert channel)
//   - L9.S.N12:0.25           (MoE shared expert channel)
//   - L9.N7601:add:0.35       (mode=add, dose=0.35, dose_unit=doseUnit)
//   - L9.N7601:mul:0.5        (mode=mul, dose=0.5)
//   - L9.N7601:raw:1.5        (mode=add, raw=1.5)
func parseSleepSteerNeuronSpecs(specs []string, defaultMode string, defaultDose float32, doseUnit string) ([]api.NeuronPushRequest, error) {
	normDefaultMode, normUnit, err := normalizeCLIModeUnit(defaultMode, doseUnit)
	if err != nil {
		return nil, err
	}
	if math.IsNaN(float64(defaultDose)) || math.IsInf(float64(defaultDose), 0) {
		return nil, fmt.Errorf("dose must be finite")
	}

	out := make([]api.NeuronPushRequest, 0, len(specs))
	for _, rawSpec := range specs {
		spec := strings.TrimSpace(rawSpec)
		if spec == "" {
			continue
		}
		req, err := parseSleepSteerNeuronSpec(spec, normDefaultMode, defaultDose, normUnit)
		if err != nil {
			return nil, err
		}
		out = append(out, req)
	}
	if len(out) > api.MaxNeuronPushes {
		return nil, fmt.Errorf("too many neurons (%d): maximum allowed is %d", len(out), api.MaxNeuronPushes)
	}
	return out, nil
}

func parseSleepSteerNeuronSpec(spec string, defaultMode string, defaultDose float32, doseUnit string) (api.NeuronPushRequest, error) {
	parts := strings.Split(spec, ":")
	if len(parts) == 0 || len(parts) > 3 {
		return api.NeuronPushRequest{}, fmt.Errorf("invalid neuron spec %q (expected ADDR[:VALUE] or ADDR:mul|raw|add:VALUE)", spec)
	}

	addr := strings.TrimSpace(parts[0])
	layer, expert, n, err := api.ParseNeuronAddress(addr)
	if err != nil {
		return api.NeuronPushRequest{}, fmt.Errorf("invalid neuron spec %q: %w", spec, err)
	}

	l := layer
	idx := n
	req := api.NeuronPushRequest{
		ID:     api.FormatNeuronAddress(layer, expert, n),
		Layer:  &l,
		Expert: expert,
		N:      &idx,
	}

	switch len(parts) {
	case 1:
		d := defaultDose
		req.Mode = defaultMode
		req.Dose = &d
		if defaultMode == api.NeuronModeAdd {
			req.DoseUnit = doseUnit
		}
	case 2:
		val, err := parseFiniteFloat32(parts[1])
		if err != nil {
			return api.NeuronPushRequest{}, fmt.Errorf("invalid neuron spec %q: %w", spec, err)
		}
		req.Mode = api.NeuronModeAdd
		req.Dose = &val
		req.DoseUnit = doseUnit
	case 3:
		kind := strings.TrimSpace(strings.ToLower(parts[1]))
		val, err := parseFiniteFloat32(parts[2])
		if err != nil {
			return api.NeuronPushRequest{}, fmt.Errorf("invalid neuron spec %q: %w", spec, err)
		}
		switch kind {
		case api.NeuronModeAdd:
			req.Mode = api.NeuronModeAdd
			req.Dose = &val
			req.DoseUnit = doseUnit
		case api.NeuronModeMul:
			req.Mode = api.NeuronModeMul
			req.Dose = &val
		case "raw":
			req.Mode = api.NeuronModeAdd
			req.Raw = &val
		default:
			return api.NeuronPushRequest{}, fmt.Errorf("invalid neuron spec %q: unsupported modifier %q (use add, mul, or raw)", spec, parts[1])
		}
	}

	return req, nil
}

func parseFiniteFloat32(s string) (float32, error) {
	trimmed := strings.TrimSpace(s)
	if trimmed == "" {
		return 0, fmt.Errorf("empty numeric value")
	}
	f, err := strconv.ParseFloat(trimmed, 32)
	if err != nil {
		return 0, fmt.Errorf("invalid float %q: %w", s, err)
	}
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("numeric value %q must be finite", s)
	}
	return float32(f), nil
}

func loadSleepSteerProbes(path string) ([]sleepSteerProbe, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read probe file %q: %w", path, err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("probe file %q is empty", path)
	}

	var probes []sleepSteerProbe
	if trimmed[0] == '[' {
		if err := json.Unmarshal(trimmed, &probes); err != nil {
			return nil, fmt.Errorf("parse probe file %q: %w", path, err)
		}
	} else {
		var wrapper struct {
			Probes []sleepSteerProbe `json:"probes"`
		}
		if err := json.Unmarshal(trimmed, &wrapper); err != nil {
			return nil, fmt.Errorf("parse probe file %q: %w", path, err)
		}
		probes = wrapper.Probes
	}
	if len(probes) == 0 {
		return nil, fmt.Errorf("probe file %q contains no probes", path)
	}
	for i := range probes {
		probes[i].Prompt = strings.TrimSpace(probes[i].Prompt)
		if probes[i].Prompt == "" {
			return nil, fmt.Errorf("probe file %q: probe[%d] has empty prompt", path, i)
		}
		probes[i].Name = strings.TrimSpace(probes[i].Name)
		if probes[i].Name == "" {
			probes[i].Name = fmt.Sprintf("probe-%d", i+1)
		}
	}
	return probes, nil
}

// scoreProbeResponse evaluates a single model response against a probe's
// deterministic rubric and returns a score in [0.0, 1.0] plus a human summary.
func scoreProbeResponse(probe sleepSteerProbe, response string) (float64, string) {
	trimmed := strings.TrimSpace(response)
	lower := strings.ToLower(response)

	totalChecks := 0
	passedChecks := 0
	var failures []string

	for _, exp := range probe.ExpectContains {
		totalChecks++
		if strings.Contains(lower, strings.ToLower(exp)) {
			passedChecks++
		} else {
			failures = append(failures, fmt.Sprintf("missing %q", exp))
		}
	}
	for _, forb := range probe.ForbidContains {
		totalChecks++
		if !strings.Contains(lower, strings.ToLower(forb)) {
			passedChecks++
		} else {
			failures = append(failures, fmt.Sprintf("forbidden %q", forb))
		}
	}
	if probe.MaxChars > 0 {
		totalChecks++
		if len(trimmed) <= probe.MaxChars {
			passedChecks++
		} else {
			failures = append(failures, fmt.Sprintf("len %d > max_chars %d", len(trimmed), probe.MaxChars))
		}
	}
	if probe.MinChars > 0 {
		totalChecks++
		if len(trimmed) >= probe.MinChars {
			passedChecks++
		} else {
			failures = append(failures, fmt.Sprintf("len %d < min_chars %d", len(trimmed), probe.MinChars))
		}
	}

	if totalChecks == 0 {
		if trimmed != "" {
			return 1.0, "non-empty response"
		}
		return 0.0, "empty response"
	}

	score := float64(passedChecks) / float64(totalChecks)
	if len(failures) == 0 {
		return score, fmt.Sprintf("passed %d/%d checks", passedChecks, totalChecks)
	}
	return score, fmt.Sprintf("passed %d/%d checks (%s)", passedChecks, totalChecks, strings.Join(failures, "; "))
}

func evaluateProbeSet(ctx context.Context, client *sleepSteerClient, model string, probes []sleepSteerProbe, candidateNeurons []api.NeuronPushRequest) ([]sleepsteer.ProbeScore, error) {
	scores := make([]sleepsteer.ProbeScore, 0, len(probes))
	for _, p := range probes {
		baseResp, err := client.generateText(ctx, model, p.Prompt, map[string]any{
			"temperature":         0,
			"sleep_steer_disable": true,
		})
		if err != nil {
			return nil, fmt.Errorf("baseline probe %q: %w", p.Name, err)
		}
		candResp, err := client.generateText(ctx, model, p.Prompt, map[string]any{
			"temperature":         0,
			"sleep_steer_disable": true,
			"neurons":             candidateNeurons,
		})
		if err != nil {
			return nil, fmt.Errorf("candidate probe %q: %w", p.Name, err)
		}
		baseScore, baseDetails := scoreProbeResponse(p, baseResp)
		candScore, candDetails := scoreProbeResponse(p, candResp)
		scores = append(scores, sleepsteer.ProbeScore{
			Name:      p.Name,
			Baseline:  baseScore,
			Candidate: candScore,
			Delta:     candScore - baseScore,
			HeldOut:   p.HeldOut,
			Details:   fmt.Sprintf("baseline: %s; candidate: %s", baseDetails, candDetails),
		})
	}
	return scores, nil
}

func newSleepSteerConsolidateCommand() *cobra.Command {
	var (
		namespace        string
		neuronSpecs      []string
		dose             float32
		doseUnit         string
		mode             string
		topK             int
		promptsPath      string
		retentionPath    string
		minTargetGain    float64
		maxRetentionDrop float64
		minHeldOut       int
		autoActivate     bool
		notes            string
		idempotencyKey   string
		parentCycleID    string
		jsonOut          bool
	)

	cmd := &cobra.Command{
		Use:   "consolidate MODEL",
		Short: "Create, optionally assess, and optionally activate a sleep-steering cycle",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			modelName := strings.TrimSpace(args[0])
			if modelName == "" {
				return fmt.Errorf("model is required")
			}
			if strings.TrimSpace(retentionPath) != "" && strings.TrimSpace(promptsPath) == "" {
				return fmt.Errorf("--retention-prompts requires --prompts")
			}

			ctx := cmd.Context()
			client := newSleepSteerClient()

			var (
				neurons []api.NeuronPushRequest
				source  string
				err     error
			)
			if len(neuronSpecs) > 0 {
				neurons, err = parseSleepSteerNeuronSpecs(neuronSpecs, mode, dose, doseUnit)
				if err != nil {
					return err
				}
				if len(neurons) == 0 {
					return fmt.Errorf("at least one valid --neuron specification is required")
				}
				source = "cli:manual"
			} else {
				if topK <= 0 {
					return fmt.Errorf("--top-k must be positive")
				}
				cappedK := topK
				if cappedK > api.MaxNeuronPushes {
					cappedK = api.MaxNeuronPushes
				}
				neurons, err = client.discoverNeurons(ctx, modelName, cappedK, mode, dose, doseUnit)
				if err != nil {
					return err
				}
				source = "cli:discover"
			}

			var targetProbes, retentionProbes []sleepSteerProbe
			if strings.TrimSpace(promptsPath) != "" {
				targetProbes, err = loadSleepSteerProbes(promptsPath)
				if err != nil {
					return err
				}
			}
			if strings.TrimSpace(retentionPath) != "" {
				retentionProbes, err = loadSleepSteerProbes(retentionPath)
				if err != nil {
					return err
				}
			}

			cycle, err := client.createCycle(ctx, sleepsteer.CreateCycleRequest{
				Namespace:      strings.TrimSpace(namespace),
				IdempotencyKey: strings.TrimSpace(idempotencyKey),
				ParentCycleID:  strings.TrimSpace(parentCycleID),
				ModelName:      modelName,
				Source:         source,
				Notes:          strings.TrimSpace(notes),
				Neurons:        neurons,
			})
			if err != nil {
				return err
			}

			if len(targetProbes) > 0 {
				targetScores, err := evaluateProbeSet(ctx, client, modelName, targetProbes, neurons)
				if err != nil {
					return err
				}
				var retentionScores []sleepsteer.ProbeScore
				if len(retentionProbes) > 0 {
					retentionScores, err = evaluateProbeSet(ctx, client, modelName, retentionProbes, neurons)
					if err != nil {
						return err
					}
				}
				gate := sleepsteer.AssessmentGate{
					MinTargetGain:    minTargetGain,
					MaxRetentionDrop: maxRetentionDrop,
					MinHeldOut:       minHeldOut,
				}
				cycle, err = client.assessCycle(ctx, cycle.CycleID, sleepSteerAssessRequest{
					Namespace:       cycle.Namespace,
					TargetProbes:    targetScores,
					RetentionProbes: retentionScores,
					Gate:            &gate,
				})
				if err != nil {
					return err
				}
			}

			out := sleepSteerConsolidateOutput{
				Cycle: cycle,
			}
			if autoActivate && cycle.Assessment != nil && cycle.Assessment.Passed {
				active, err := client.activateCycle(ctx, cycle.CycleID, cycle.Namespace, false)
				if err != nil {
					return err
				}
				out.Activated = true
				out.Active = active
			}

			if jsonOut {
				return encodeSleepSteerJSON(cmd.OutOrStdout(), out)
			}

			w := cmd.OutOrStdout()
			fmt.Fprintf(w, "Cycle:      %s\n", cycle.CycleID)
			fmt.Fprintf(w, "Namespace:  %s\n", cycle.Namespace)
			fmt.Fprintf(w, "Model:      %s\n", cycle.ModelName)
			fmt.Fprintf(w, "Status:     %s\n", cycle.Status)
			fmt.Fprintf(w, "Neurons:    %d (%s)\n", len(cycle.Neurons), formatNeuronPushSummary(cycle.Neurons))
			if cycle.Assessment != nil {
				verdict := "FAILED"
				if cycle.Assessment.Passed {
					verdict = "PASSED"
				}
				fmt.Fprintf(w, "Assessment: %s (target gain %+.3f [%.3f -> %.3f], retention drop %.3f, held-out %d)\n",
					verdict,
					cycle.Assessment.TargetGain,
					cycle.Assessment.TargetBaselineMean,
					cycle.Assessment.TargetCandidateMean,
					cycle.Assessment.RetentionDrop,
					cycle.Assessment.HeldOutCount,
				)
				for _, reason := range cycle.Assessment.Reasons {
					fmt.Fprintf(w, "  reason: %s\n", reason)
				}
			}
			if out.Activated && out.Active != nil {
				fmt.Fprintf(w, "Activated:  yes (rollback depth %d)\n", len(out.Active.PreviousCycleIDs))
			} else if autoActivate {
				fmt.Fprintf(w, "Activated:  no (assessment required and must pass)\n")
			}
			return nil
		},
	}

	cmd.Flags().StringVar(&namespace, "namespace", sleepsteer.DefaultNamespace, "Sleep-steering namespace")
	cmd.Flags().StringSliceVar(&neuronSpecs, "neuron", nil, "Neuron steer spec (repeatable, e.g. L9.N7601:0.35, L9.E3.N12:-0.25, L9.N7601:mul:0.5, L9.N7601:raw:1.5)")
	cmd.Flags().Float32Var(&dose, "dose", 0.35, "Default dose for discovered channels or --neuron specs without an explicit value")
	cmd.Flags().StringVar(&doseUnit, "dose-unit", api.DoseUnitLength, "Dose unit for add mode (length or residual)")
	cmd.Flags().StringVar(&mode, "mode", api.NeuronModeAdd, "Default steering mode for discovered channels or bare --neuron addresses (add or mul)")
	cmd.Flags().IntVar(&topK, "top-k", 2, "Maximum discovered channels to select when --neuron is omitted (capped at 8)")
	cmd.Flags().StringVar(&promptsPath, "prompts", "", "Path to JSON file of target evaluation probes")
	cmd.Flags().StringVar(&retentionPath, "retention-prompts", "", "Optional path to JSON file of retention evaluation probes")
	cmd.Flags().Float64Var(&minTargetGain, "min-target-gain", 0.05, "Minimum required mean target gain to pass assessment")
	cmd.Flags().Float64Var(&maxRetentionDrop, "max-retention-drop", 0.05, "Maximum allowed mean retention drop to pass assessment")
	cmd.Flags().IntVar(&minHeldOut, "min-held-out", 0, "Minimum number of held-out target probes required to pass assessment")
	cmd.Flags().BoolVar(&autoActivate, "auto-activate", false, "Automatically activate the cycle if assessment passes")
	cmd.Flags().StringVar(&notes, "notes", "", "Optional provenance or operator notes for the cycle")
	cmd.Flags().StringVar(&idempotencyKey, "idempotency-key", "", "Optional idempotency key for cycle creation")
	cmd.Flags().StringVar(&parentCycleID, "parent", "", "Optional parent cycle ID")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print structured JSON output")
	return cmd
}

func newSleepSteerStatusCommand() *cobra.Command {
	var (
		namespace  string
		showCycles bool
		jsonOut    bool
	)

	cmd := &cobra.Command{
		Use:   "status",
		Short: "Inspect active sleep-steering profiles and recent consolidation cycles",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			ctx := cmd.Context()
			client := newSleepSteerClient()

			ns := strings.TrimSpace(namespace)
			activeResp, err := client.active(ctx, ns)
			if err != nil {
				return err
			}

			var cycles []*sleepsteer.Cycle
			if showCycles {
				cyclesNS := ns
				if cyclesNS == "" {
					cyclesNS = sleepsteer.DefaultNamespace
				}
				cyclesResp, err := client.listCycles(ctx, cyclesNS, "", "")
				if err != nil {
					return err
				}
				cycles = cyclesResp.Cycles
			}

			statusOut := sleepSteerStatusOutput{
				Namespace: ns,
				Active:    activeResp.Active,
				Profiles:  activeResp.Profiles,
				Cycles:    cycles,
			}

			if jsonOut {
				return encodeSleepSteerJSON(cmd.OutOrStdout(), statusOut)
			}

			w := cmd.OutOrStdout()
			if len(activeResp.Profiles) == 0 {
				fmt.Fprintln(w, "No active sleep-steer profiles.")
			} else {
				tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
				fmt.Fprintln(tw, "NAMESPACE\tACTIVE_CYCLE\tMODEL\tDIGEST\tNEURONS\tROLLBACK_DEPTH")
				for _, p := range activeResp.Profiles {
					cycleID := p.ActiveCycleID
					if cycleID == "" {
						cycleID = "-"
					}
					modelName := p.ModelName
					if modelName == "" {
						modelName = "-"
					}
					fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%d\n",
						p.Namespace,
						cycleID,
						modelName,
						shortDigestPrefix(p.BlobDigest),
						len(p.Neurons),
						len(p.PreviousCycleIDs),
					)
				}
				if err := tw.Flush(); err != nil {
					return err
				}
			}

			if showCycles {
				fmt.Fprintln(w)
				if len(cycles) == 0 {
					fmt.Fprintln(w, "No recent sleep-steer cycles.")
				} else {
					tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
					fmt.Fprintln(tw, "CYCLE_ID\tSTATUS\tMODEL\tNEURONS\tTARGET_GAIN\tRETENTION_DROP")
					for _, cyc := range cycles {
						gain := "-"
						drop := "-"
						if cyc.Assessment != nil {
							gain = fmt.Sprintf("%+.3f", cyc.Assessment.TargetGain)
							drop = fmt.Sprintf("%.3f", cyc.Assessment.RetentionDrop)
						}
						fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%s\t%s\n",
							cyc.CycleID,
							cyc.Status,
							cyc.ModelName,
							len(cyc.Neurons),
							gain,
							drop,
						)
					}
					if err := tw.Flush(); err != nil {
						return err
					}
				}
			}
			return nil
		},
	}

	cmd.Flags().StringVar(&namespace, "namespace", "", "Optional namespace to inspect (empty lists all active namespaces and default cycles)")
	cmd.Flags().BoolVar(&showCycles, "cycles", true, "Also display recent consolidation cycles")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print structured JSON output")
	return cmd
}

func newSleepSteerActivateCommand() *cobra.Command {
	var (
		namespace string
		force     bool
		jsonOut   bool
	)

	cmd := &cobra.Command{
		Use:   "activate CYCLE_ID",
		Short: "Activate a sleep-steering consolidation cycle",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cycleID := strings.TrimSpace(args[0])
			if cycleID == "" {
				return fmt.Errorf("cycle id is required")
			}

			client := newSleepSteerClient()
			profile, err := client.activateCycle(cmd.Context(), cycleID, strings.TrimSpace(namespace), force)
			if err != nil {
				return err
			}

			if jsonOut {
				return encodeSleepSteerJSON(cmd.OutOrStdout(), profile)
			}

			w := cmd.OutOrStdout()
			fmt.Fprintf(w, "Activated cycle %s in namespace %s (model=%s, neurons=%d, rollback_depth=%d",
				profile.ActiveCycleID,
				profile.Namespace,
				profile.ModelName,
				len(profile.Neurons),
				len(profile.PreviousCycleIDs),
			)
			if profile.Forced {
				fmt.Fprint(w, ", forced=true")
			}
			fmt.Fprintln(w, ")")
			return nil
		},
	}

	cmd.Flags().StringVar(&namespace, "namespace", sleepsteer.DefaultNamespace, "Sleep-steering namespace")
	cmd.Flags().BoolVar(&force, "force", false, "Force activation even if assessment has not passed")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print structured JSON output")
	return cmd
}

func newSleepSteerRollbackCommand() *cobra.Command {
	var (
		namespace string
		jsonOut   bool
	)

	cmd := &cobra.Command{
		Use:   "rollback",
		Short: "Roll back to the immediately preceding active sleep-steering profile",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			client := newSleepSteerClient()
			profile, err := client.rollback(cmd.Context(), strings.TrimSpace(namespace))
			if err != nil {
				return err
			}

			if jsonOut {
				return encodeSleepSteerJSON(cmd.OutOrStdout(), profile)
			}

			w := cmd.OutOrStdout()
			if profile.ActiveCycleID == "" {
				fmt.Fprintf(w, "Rolled back namespace %s to unsteered baseline (rollback_depth=%d)\n",
					profile.Namespace, len(profile.PreviousCycleIDs))
				return nil
			}
			fmt.Fprintf(w, "Rolled back namespace %s to cycle %s (model=%s, neurons=%d, rollback_depth=%d)\n",
				profile.Namespace,
				profile.ActiveCycleID,
				profile.ModelName,
				len(profile.Neurons),
				len(profile.PreviousCycleIDs),
			)
			return nil
		},
	}

	cmd.Flags().StringVar(&namespace, "namespace", sleepsteer.DefaultNamespace, "Sleep-steering namespace")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print structured JSON output")
	return cmd
}

func newSleepSteerResetCommand() *cobra.Command {
	var (
		namespace string
		reason    string
		jsonOut   bool
	)

	cmd := &cobra.Command{
		Use:   "reset",
		Short: "Fast-memory reset: clear active sleep steering for a namespace",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			client := newSleepSteerClient()
			profile, err := client.reset(cmd.Context(), strings.TrimSpace(namespace), reason)
			if err != nil {
				return err
			}

			if jsonOut {
				return encodeSleepSteerJSON(cmd.OutOrStdout(), profile)
			}

			w := cmd.OutOrStdout()
			if profile.ResetReason != "" {
				fmt.Fprintf(w, "Reset fast-memory steering for namespace %s (reason: %s)\n", profile.Namespace, profile.ResetReason)
			} else {
				fmt.Fprintf(w, "Reset fast-memory steering for namespace %s\n", profile.Namespace)
			}
			return nil
		},
	}

	cmd.Flags().StringVar(&namespace, "namespace", sleepsteer.DefaultNamespace, "Sleep-steering namespace")
	cmd.Flags().StringVar(&reason, "reason", "", "Optional reason recorded with the fast-memory reset")
	cmd.Flags().BoolVar(&jsonOut, "json", false, "Print structured JSON output")
	return cmd
}

func encodeSleepSteerJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func shortDigestPrefix(digest string) string {
	d := strings.TrimSpace(digest)
	if d == "" {
		return "-"
	}
	if strings.HasPrefix(d, "sha256:") {
		hexPart := d[len("sha256:"):]
		if len(hexPart) > 12 {
			return "sha256:" + hexPart[:12]
		}
		return d
	}
	if len(d) > 12 {
		return d[:12]
	}
	return d
}

func formatNeuronPushSummary(neurons []api.NeuronPushRequest) string {
	if len(neurons) == 0 {
		return "none"
	}
	parts := make([]string, 0, len(neurons))
	for _, n := range neurons {
		addr := n.ID
		if addr == "" && n.Layer != nil && n.N != nil {
			addr = api.FormatNeuronAddress(*n.Layer, n.Expert, *n.N)
		}
		switch {
		case n.Mode == api.NeuronModeMul && n.Dose != nil:
			parts = append(parts, fmt.Sprintf("%s:mul:%.3g", addr, *n.Dose))
		case n.Raw != nil:
			parts = append(parts, fmt.Sprintf("%s:raw:%.3g", addr, *n.Raw))
		case n.Dose != nil:
			parts = append(parts, fmt.Sprintf("%s:%.3g", addr, *n.Dose))
		default:
			parts = append(parts, addr)
		}
	}
	return strings.Join(parts, ", ")
}
