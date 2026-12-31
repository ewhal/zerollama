package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/google/uuid"
)

func writeSleepDeployment(t *testing.T, root, ns, cycle string, generation int) string {
	t.Helper()
	target := "sleep-" + cycle + ":latest"
	manifestPath := filepath.Join(root, "manifests", "registry.ollama.ai", "library", "sleep-"+cycle, "latest")
	raw := []byte(`{"schemaVersion":2,"config":{},"layers":[]}`)
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, raw, 0600); err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(raw)
	state := map[string]any{"version": 1, "generation": generation, "namespace": ns, "current": map[string]any{"cycle_id": cycle, "target": target, "manifest_digest": hex.EncodeToString(digest[:])}, "history": []any{}}
	encoded, err := json.Marshal(state)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "sleep", ns, "active.json")
	if err = os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, encoded, 0600); err != nil {
		t.Fatal(err)
	}
	return target
}
func TestSleepAliasResolvesDistinctVersionAndSurvivesNewServer(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	first := writeSleepDeployment(t, root, "lab", uuid.NewString(), 1)
	served, aliased, err := resolveAlias("sleep/lab")
	if err != nil || !aliased || served != first {
		t.Fatalf("%s %v %v", served, aliased, err)
	}
	second := writeSleepDeployment(t, root, "lab", uuid.NewString(), 2)
	next, _, err := resolveAlias("sleep/lab")
	if err != nil || next != second || served != first {
		t.Fatalf("%s %s %v", served, next, err)
	}
	// No process-global overlay/cache was populated: file state alone resolves.
	next, _, err = resolveSleepAlias("sleep/lab")
	if err != nil || next != second {
		t.Fatalf("%s %v", next, err)
	}
}
func TestSleepAliasFailsClosedOnMissingOrChangedManifest(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	if _, _, err := resolveAlias("sleep/missing"); err == nil {
		t.Fatal("missing deployment accepted")
	}
	cycle := uuid.NewString()
	writeSleepDeployment(t, root, "lab", cycle, 1)
	path := filepath.Join(root, "manifests", "registry.ollama.ai", "library", "sleep-"+cycle, "latest")
	if err := os.WriteFile(path, []byte(`{"schemaVersion":2,"layers":[],"changed":true}`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := resolveAlias("sleep/lab"); err == nil {
		t.Fatal("mutated tag accepted")
	}
	t.Setenv("ZEROLLAMA_SLEEP", "0")
	if _, _, err := resolveAlias("sleep/lab"); err == nil {
		t.Fatal("disabled deployment accepted")
	}
}
func TestSleepAliasRejectsInvalidNamespacesAndState(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	t.Setenv("ZEROLLAMA_SLEEP", "1")
	for _, name := range []string{"sleep/../lab", "sleep/lab:latest", "sleep/"} {
		if _, _, err := resolveAlias(name); err == nil {
			t.Fatalf("accepted %s", name)
		}
	}
	writeSleepDeployment(t, root, "lab", uuid.NewString(), 0)
	if _, _, err := resolveAlias("sleep/lab"); err == nil {
		t.Fatal("invalid generation accepted")
	}
}
