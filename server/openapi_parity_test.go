package server

import (
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/server/openapi"
)

var ginParamRe = regexp.MustCompile(`[:*]([A-Za-z0-9_]+)`)

// normalizeGinPath converts Gin parameter syntax (:id, *filepath) to OpenAPI
// template syntax ({id}, {filepath}) so registered routes can be compared
// directly against server/openapi/openapi.yaml.
func normalizeGinPath(p string) string {
	return ginParamRe.ReplaceAllString(p, `{$1}`)
}

// openapiUndocumentedAllowed lists registered routes intentionally omitted from
// server/openapi/openapi.yaml (root liveness, internal blob/KV plumbing, auth
// compat, or short aliases). New public endpoints should be added to
// openapi.yaml rather than added here.
var openapiUndocumentedAllowed = map[string]string{
	"/":                           "root liveness text probe",
	"/docs/":                      "trailing-slash alias for /docs",
	"/api/blobs/{digest}":         "internal OCI blob upload/HEAD plumbing",
	"/api/kv/blob/{digest}":       "internal KV cache blob storage plumbing",
	"/api/me":                     "upstream cloud auth compatibility",
	"/api/signout":                "upstream cloud auth compatibility",
	"/api/user/keys/{encodedKey}": "upstream cloud auth compatibility",
	"/rerank":                     "short alias for /api/rerank",
}

func TestOpenAPIRouteParity(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	// Enable /api/train/* registration so training routes are included in parity checks.
	t.Setenv("ZEROLLAMA_SLURM_SUBMIT", "1")
	s := &Server{}
	h, err := s.GenerateRoutes(nil)
	if err != nil {
		t.Fatalf("GenerateRoutes: %v", err)
	}
	engine, ok := h.(*gin.Engine)
	if !ok {
		t.Fatalf("expected *gin.Engine, got %T", h)
	}

	doc, err := openapi.Document("http://127.0.0.1:11434")
	if err != nil {
		t.Fatalf("openapi.Document: %v", err)
	}
	rawPaths, ok := doc["paths"].(map[string]any)
	if !ok {
		t.Fatalf("openapi paths missing or invalid")
	}

	registered := map[string]bool{}
	for _, ri := range engine.Routes() {
		registered[normalizeGinPath(ri.Path)] = true
	}

	var undocumented []string
	for p := range registered {
		if strings.HasPrefix(p, "/internal/") {
			continue
		}
		if _, inSpec := rawPaths[p]; inSpec {
			continue
		}
		if _, allowed := openapiUndocumentedAllowed[p]; allowed {
			continue
		}
		undocumented = append(undocumented, p)
	}
	sort.Strings(undocumented)
	if len(undocumented) > 0 {
		t.Errorf("registered routes missing from server/openapi/openapi.yaml:\n  %s", strings.Join(undocumented, "\n  "))
	}

	var phantom []string
	for p := range rawPaths {
		if !registered[p] {
			phantom = append(phantom, p)
		}
	}
	sort.Strings(phantom)
	if len(phantom) > 0 {
		t.Errorf("paths in server/openapi/openapi.yaml not registered in GenerateRoutes:\n  %s", strings.Join(phantom, "\n  "))
	}
}
