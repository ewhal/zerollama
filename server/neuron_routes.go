package server

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

// registerNeuronRoutes mounts the Living Atlas (/api/atlas/*) and Neuron
// Catalog (/api/neurons/*) HTTP routes onto r.
func (s *Server) registerNeuronRoutes(r *gin.Engine) {
	// Living Atlas
	r.GET("/api/atlas/:model", s.AtlasModelHandler)
	r.GET("/api/atlas/:model/layers/:layer", s.AtlasLayerHandler)
	r.GET("/api/atlas/:model/tokens", s.AtlasTokensHandler)
	r.GET("/api/atlas/:model/observe", s.AtlasObserveHandler)
	r.GET("/api/atlas/:model/discover", s.AtlasDiscoverHandler)

	// Neuron Catalog
	r.GET("/api/neurons", s.NeuronsModelsHandler)
	r.POST("/api/neurons/column-norms", s.NeuronColumnNormsHandler)
	r.POST("/api/neurons/attach", s.NeuronAttachHandler)
	// Single wildcard under :model avoids Gin radix conflict between static
	// "search" and param ":layer/:neuron" children on the same :model node.
	r.GET("/api/neurons/:model/*action", s.NeuronModelDispatchHandler)
}

// NeuronModelDispatchHandler dispatches GET /api/neurons/:model/*action to
// either NeuronSearchHandler (action == "search") or neuronLookupByTokens
// (action == "<layer>/<neuron>").
func (s *Server) NeuronModelDispatchHandler(c *gin.Context) {
	action := strings.TrimPrefix(c.Param("action"), "/")
	if action == "search" {
		s.NeuronSearchHandler(c)
		return
	}
	parts := strings.Split(action, "/")
	if len(parts) == 2 && parts[0] != "" && parts[1] != "" {
		s.neuronLookupByTokens(c, c.Param("model"), parts[0], parts[1])
		return
	}
	c.JSON(http.StatusNotFound, gin.H{"error": "not found"})
}

// NeuronsModelsHandler lists catalog model names.
func (s *Server) NeuronsModelsHandler(c *gin.Context) {
	path := catalogPathForName(c.Query("model"))
	models, err := neuroncatalog.ModelsWithModelCatalog(path)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, gin.H{"models": models})
}

// NeuronSearchHandler serves GET /api/neurons/:model/search?q=...
func (s *Server) NeuronSearchHandler(c *gin.Context) {
	model := c.Param("model")
	q := c.Query("q")
	hits, err := neuroncatalog.SearchWithModelCatalog(model, q, catalogPathForName(model))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	out := make([]gin.H, 0, len(hits))
	for _, r := range hits {
		out = append(out, gin.H{
			"model":    r.Model,
			"id":       r.ID(),
			"layer":    r.Layer,
			"n":        r.N,
			"sign":     r.Sign,
			"label":    r.Label,
			"peak_raw": r.PeakRaw,
			"status":   r.Status,
		})
	}
	c.JSON(http.StatusOK, gin.H{"model": model, "q": strings.TrimSpace(q), "neurons": out})
}

// NeuronLookupHandler serves GET /api/neurons/:model/:layer/:neuron
// e.g. /api/neurons/qwen3-8b/L9/n7601
func (s *Server) NeuronLookupHandler(c *gin.Context) {
	s.neuronLookupByTokens(c, c.Param("model"), c.Param("layer"), c.Param("neuron"))
}

func (s *Server) neuronLookupByTokens(c *gin.Context, model, layerTok, neuronTok string) {
	id, err := joinNeuronPath(layerTok, neuronTok)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	rec, ok, err := neuroncatalog.LookupWithModelCatalog(model, id, catalogPathForName(model))
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if !ok {
		c.JSON(http.StatusNotFound, gin.H{"error": "neuron not found"})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"model":               rec.Model,
		"id":                  rec.ID(),
		"layer":               rec.Layer,
		"n":                   rec.N,
		"sign":                rec.Sign,
		"label":               rec.Label,
		"peak_raw":            rec.PeakRaw,
		"written_length":      rec.WrittenLength,
		"status":              rec.Status,
		"span":                rec.Span,
		"architecture":        rec.Architecture,
		"block_count":         rec.BlockCount,
		"embedding_length":    rec.EmbeddingLen,
		"feed_forward_length": rec.FeedForward,
		"source_url":          rec.SourceURL,
	})
}

func catalogPathForName(modelName string) string {
	modelName = strings.TrimSpace(modelName)
	if modelName == "" {
		return ""
	}
	m, err := GetModel(modelName)
	if err != nil {
		return ""
	}
	return neuronCatalogPath(m)
}

func joinNeuronPath(layerTok, neuronTok string) (string, error) {
	layerTok = strings.TrimSpace(layerTok)
	neuronTok = strings.TrimSpace(neuronTok)
	if layerTok == "" || neuronTok == "" {
		return "", fmt.Errorf("layer and neuron path segments are required")
	}
	// Accept L9 / n7601 or bare 9 / 7601.
	layerStr := strings.TrimPrefix(strings.TrimPrefix(layerTok, "L"), "l")
	nStr := strings.TrimPrefix(strings.TrimPrefix(neuronTok, "N"), "n")
	layer, err := strconv.Atoi(layerStr)
	if err != nil {
		return "", fmt.Errorf("bad layer %q", layerTok)
	}
	n, err := strconv.Atoi(nStr)
	if err != nil {
		return "", fmt.Errorf("bad neuron %q", neuronTok)
	}
	return api.FormatNeuronID(layer, n), nil
}
