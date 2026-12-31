package server

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// The active pointer is atomically published by the explicit sleep lab CLI.
// Resolve once per request to a cycle-specific name so a later pointer change
// cannot retarget that request or reuse a different version's model/cache key.
func resolveSleepAlias(name string) (string, bool, error) {
	if !strings.HasPrefix(name, "sleep/") {
		return name, false, nil
	}
	if !envconfig.Bool("ZEROLLAMA_SLEEP")() {
		return "", true, errSleepDisabled
	}
	namespace := strings.TrimPrefix(name, "sleep/")
	if !sleepNamespace.MatchString(namespace) {
		return "", true, fmt.Errorf("invalid sleep namespace alias %q", name)
	}
	path := filepath.Join(envconfig.Models(), "sleep", namespace, "active.json")
	f, err := os.Open(path)
	if err != nil {
		return "", true, fmt.Errorf("sleep namespace has no readable active deployment: %w", err)
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, (4<<20)+1))
	if err != nil || len(raw) > 4<<20 {
		return "", true, fmt.Errorf("invalid sleep activation state")
	}
	var state struct {
		Version    int    `json:"version"`
		Generation int64  `json:"generation"`
		Namespace  string `json:"namespace"`
		Current    struct {
			CycleID        string `json:"cycle_id"`
			Target         string `json:"target"`
			ManifestDigest string `json:"manifest_digest"`
		} `json:"current"`
	}
	if json.Unmarshal(raw, &state) != nil || state.Version != 1 || state.Generation < 1 || state.Namespace != namespace || !validSleepID(state.Current.CycleID) || state.Current.Target != "sleep-"+state.Current.CycleID+":latest" {
		return "", true, fmt.Errorf("invalid sleep activation state")
	}
	pinned, err := manifest.ParseNamedManifest(model.ParseName(state.Current.Target))
	if err != nil {
		return "", true, fmt.Errorf("active sleep manifest unavailable: %w", err)
	}
	if pinned.Digest() != state.Current.ManifestDigest {
		return "", true, fmt.Errorf("active sleep manifest changed; refusing stale deployment")
	}
	return state.Current.Target, true, nil
}
