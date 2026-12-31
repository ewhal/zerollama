package server

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestShowParameterOrderingStable(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	config, _ := json.Marshal(model.ConfigV2{ModelFormat: "safetensors", Capabilities: []string{"completion"}})
	cfg, err := manifest.NewLayer(bytes.NewReader(config), "application/vnd.docker.container.image.v1+json")
	if err != nil {
		t.Fatal(err)
	}
	options := []byte(`{"temperature":0,"stop":["second","first"],"num_ctx":1024}`)
	params, err := manifest.NewLayer(bytes.NewReader(options), "application/vnd.ollama.image.params")
	if err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("show-stability")
	if err := manifest.WriteManifest(name, cfg, []manifest.Layer{params}); err != nil {
		t.Fatal(err)
	}
	var previous *api.ShowResponse
	for i := 0; i < 40; i++ {
		response, err := GetModelInfo(api.ShowRequest{Model: name.String()})
		if err != nil {
			t.Fatal(err)
		}
		if previous != nil && (response.Parameters != previous.Parameters || response.Modelfile != previous.Modelfile) {
			t.Fatal("show changed despite identical manifest")
		}
		previous = response
	}
	want := "PARAMETER num_ctx 1024\nPARAMETER stop second\nPARAMETER stop first\nPARAMETER temperature 0\n"
	if !strings.Contains(previous.Modelfile, want) {
		t.Fatalf("unexpected parameter ordering: %s", previous.Modelfile)
	}
	if strings.Index(previous.Parameters, "num_ctx") > strings.Index(previous.Parameters, "stop") || strings.Index(previous.Parameters, "second") > strings.Index(previous.Parameters, "first") {
		t.Fatalf("parameter display reordered values: %s", previous.Parameters)
	}
}
