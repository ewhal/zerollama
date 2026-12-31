package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/sleepsteer"
)

type sleepSteerCreateCycleRequest struct {
	sleepsteer.CreateCycleRequest
	Model string `json:"model,omitempty"`
}

type sleepSteerListCyclesResponse struct {
	Namespace string              `json:"namespace"`
	Cycles    []*sleepsteer.Cycle `json:"cycles"`
}

type sleepSteerAssessCycleRequest struct {
	Namespace       string                     `json:"namespace,omitempty"`
	TargetProbes    []sleepsteer.ProbeScore    `json:"target_probes"`
	RetentionProbes []sleepsteer.ProbeScore    `json:"retention_probes,omitempty"`
	Gate            *sleepsteer.AssessmentGate `json:"gate,omitempty"`
}

type sleepSteerActivateRequest struct {
	Namespace string `json:"namespace,omitempty"`
	Force     bool   `json:"force,omitempty"`
}

type sleepSteerRollbackRequest struct {
	Namespace string `json:"namespace,omitempty"`
}

type sleepSteerResetRequest struct {
	Namespace string `json:"namespace,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

type sleepSteerActiveByNamespaceResponse struct {
	Namespace string                      `json:"namespace"`
	Active    *sleepsteer.ActiveProfile   `json:"active"`
	Profiles  []*sleepsteer.ActiveProfile `json:"profiles"`
}

type sleepSteerListActiveResponse struct {
	Profiles []*sleepsteer.ActiveProfile `json:"profiles"`
}

func (s *Server) sleepSteerStore() (*sleepsteer.Store, error) {
	if s == nil {
		return nil, fmt.Errorf("sleepsteer: server is nil")
	}
	s.sleepSteerMu.Lock()
	defer s.sleepSteerMu.Unlock()
	if s.sleepSteer != nil {
		return s.sleepSteer, nil
	}
	store, err := sleepsteer.NewStore(filepath.Join(envconfig.Models(), "sleep-steer"))
	if err != nil {
		return nil, err
	}
	s.sleepSteer = store
	return store, nil
}

func (s *Server) registerSleepSteerRoutes(r *gin.Engine) {
	r.POST("/api/sleep/steer/cycles", s.SleepSteerCreateCycleHandler)
	r.GET("/api/sleep/steer/cycles", s.SleepSteerListCyclesHandler)
	r.GET("/api/sleep/steer/cycles/:id", s.SleepSteerGetCycleHandler)
	r.POST("/api/sleep/steer/cycles/:id/assess", s.SleepSteerAssessCycleHandler)
	r.POST("/api/sleep/steer/cycles/:id/activate", s.SleepSteerActivateCycleHandler)
	r.POST("/api/sleep/steer/rollback", s.SleepSteerRollbackHandler)
	r.POST("/api/sleep/steer/reset", s.SleepSteerResetHandler)
	r.GET("/api/sleep/steer/active", s.SleepSteerActiveHandler)
}

func writeSleepSteerError(c *gin.Context, err error) {
	status := http.StatusInternalServerError
	switch {
	case errors.Is(err, sleepsteer.ErrInvalidNamespace),
		errors.Is(err, sleepsteer.ErrInvalidCycleID),
		errors.Is(err, sleepsteer.ErrInvalidRequest),
		errors.Is(err, sleepsteer.ErrNeuronLimitExceeded):
		status = http.StatusBadRequest
	case errors.Is(err, sleepsteer.ErrNotFound):
		status = http.StatusNotFound
	case errors.Is(err, sleepsteer.ErrIdempotencyConflict),
		errors.Is(err, sleepsteer.ErrNothingToRollback):
		status = http.StatusConflict
	case errors.Is(err, sleepsteer.ErrAssessmentRequired),
		errors.Is(err, sleepsteer.ErrAssessmentFailed):
		status = http.StatusPreconditionFailed
	}
	c.JSON(status, gin.H{"error": err.Error()})
}

func bindOptionalJSON(c *gin.Context, dst any) error {
	if c.Request == nil || c.Request.Body == nil || c.Request.Body == http.NoBody {
		return nil
	}
	raw, err := io.ReadAll(io.LimitReader(c.Request.Body, 4<<20))
	if err != nil {
		return err
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil
	}
	return json.Unmarshal(raw, dst)
}

// SleepSteerCreateCycleHandler handles POST /api/sleep/steer/cycles.
func (s *Server) SleepSteerCreateCycleHandler(c *gin.Context) {
	var req sleepSteerCreateCycleRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if strings.TrimSpace(req.ModelName) == "" && strings.TrimSpace(req.Model) != "" {
		req.ModelName = strings.TrimSpace(req.Model)
	}
	req.ModelName = strings.TrimSpace(req.ModelName)
	req.BlobDigest = strings.TrimSpace(req.BlobDigest)

	// Best-effort enrichment from local model metadata without failing synthetic/offline cycles.
	if req.BlobDigest == "" && req.ModelName != "" {
		if m, err := GetModel(req.ModelName); err == nil && m != nil {
			req.BlobDigest = strings.TrimSpace(m.WeightBlobDigest)
			if req.Fingerprint == (sleepsteer.ModelFingerprint{}) && !m.IsMLX() && strings.TrimSpace(m.ModelPath) != "" {
				if fp, err := neuronFingerprint(m); err == nil {
					req.Fingerprint = sleepsteer.ModelFingerprint{
						Architecture:      fp.Architecture,
						BlockCount:        fp.BlockCount,
						EmbeddingLength:   fp.EmbeddingLen,
						FeedForwardLength: fp.FeedForward,
					}
				}
			}
		}
	}

	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	cycle, replayed, err := store.CreateCycle(req.CreateCycleRequest)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	if replayed {
		c.Header("X-SleepSteer-Replayed", "true")
		c.JSON(http.StatusOK, cycle)
		return
	}
	c.JSON(http.StatusCreated, cycle)
}

// SleepSteerListCyclesHandler handles GET /api/sleep/steer/cycles.
func (s *Server) SleepSteerListCyclesHandler(c *gin.Context) {
	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	ns, err := sleepsteer.ValidateNamespace(c.Query("namespace"))
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	cycles, err := store.ListCycles(ns)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}

	modelFilter := strings.ToLower(strings.TrimSpace(c.Query("model")))
	statusFilter := strings.TrimSpace(c.Query("status"))

	filtered := make([]*sleepsteer.Cycle, 0, len(cycles))
	for _, cyc := range cycles {
		if modelFilter != "" && !strings.Contains(strings.ToLower(cyc.ModelName), modelFilter) {
			continue
		}
		if statusFilter != "" && string(cyc.Status) != statusFilter {
			continue
		}
		filtered = append(filtered, cyc)
	}

	c.JSON(http.StatusOK, sleepSteerListCyclesResponse{
		Namespace: ns,
		Cycles:    filtered,
	})
}

// SleepSteerGetCycleHandler handles GET /api/sleep/steer/cycles/:id.
func (s *Server) SleepSteerGetCycleHandler(c *gin.Context) {
	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	cycle, err := store.GetCycle(c.Query("namespace"), c.Param("id"))
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	c.JSON(http.StatusOK, cycle)
}

// SleepSteerAssessCycleHandler handles POST /api/sleep/steer/cycles/:id/assess.
func (s *Server) SleepSteerAssessCycleHandler(c *gin.Context) {
	var req sleepSteerAssessCycleRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if len(req.TargetProbes) == 0 {
		c.JSON(http.StatusBadRequest, gin.H{"error": "target_probes must be non-empty"})
		return
	}

	ns := req.Namespace
	if ns == "" {
		ns = c.Query("namespace")
	}

	gate := sleepsteer.DefaultAssessmentGate()
	if req.Gate != nil {
		gate = *req.Gate
	}

	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	report := sleepsteer.EvaluateAssessment(req.TargetProbes, req.RetentionProbes, gate)
	cycle, err := store.RecordAssessment(ns, c.Param("id"), report)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	c.JSON(http.StatusOK, cycle)
}

// SleepSteerActivateCycleHandler handles POST /api/sleep/steer/cycles/:id/activate.
func (s *Server) SleepSteerActivateCycleHandler(c *gin.Context) {
	var req sleepSteerActivateRequest
	if err := bindOptionalJSON(c, &req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	ns := req.Namespace
	if ns == "" {
		ns = c.Query("namespace")
	}
	id := c.Param("id")

	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	cycle, err := store.GetCycle(ns, id)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}

	if cycleDigest := strings.TrimSpace(cycle.BlobDigest); cycleDigest != "" && strings.TrimSpace(cycle.ModelName) != "" {
		if m, err := GetModel(cycle.ModelName); err == nil && m != nil {
			if liveDigest := strings.TrimSpace(m.WeightBlobDigest); liveDigest != "" && liveDigest != cycleDigest {
				c.JSON(http.StatusConflict, gin.H{
					"error": fmt.Sprintf(
						"sleepsteer: blob_digest mismatch for model %q (cycle=%s, model=%s)",
						cycle.ModelName, cycleDigest, liveDigest,
					),
				})
				return
			}
		}
	}

	profile, err := store.Activate(ns, id, req.Force)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	c.JSON(http.StatusOK, profile)
}

// SleepSteerRollbackHandler handles POST /api/sleep/steer/rollback.
func (s *Server) SleepSteerRollbackHandler(c *gin.Context) {
	var req sleepSteerRollbackRequest
	if err := bindOptionalJSON(c, &req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	ns := req.Namespace
	if ns == "" {
		ns = c.Query("namespace")
	}

	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	profile, err := store.Rollback(ns)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	c.JSON(http.StatusOK, profile)
}

// SleepSteerResetHandler handles POST /api/sleep/steer/reset.
func (s *Server) SleepSteerResetHandler(c *gin.Context) {
	var req sleepSteerResetRequest
	if err := bindOptionalJSON(c, &req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	ns := req.Namespace
	if ns == "" {
		ns = c.Query("namespace")
	}

	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	profile, err := store.ResetFastMemory(ns, req.Reason)
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	c.JSON(http.StatusOK, profile)
}

// SleepSteerActiveHandler handles GET /api/sleep/steer/active.
func (s *Server) SleepSteerActiveHandler(c *gin.Context) {
	store, err := s.sleepSteerStore()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}

	if nsParam, hasNS := c.GetQuery("namespace"); hasNS {
		validNs, err := sleepsteer.ValidateNamespace(nsParam)
		if err != nil {
			writeSleepSteerError(c, err)
			return
		}
		profile, err := store.GetActive(validNs)
		if err != nil && !errors.Is(err, sleepsteer.ErrNotFound) {
			writeSleepSteerError(c, err)
			return
		}
		if profile == nil || errors.Is(err, sleepsteer.ErrNotFound) {
			c.JSON(http.StatusOK, sleepSteerActiveByNamespaceResponse{
				Namespace: validNs,
				Active:    nil,
				Profiles:  []*sleepsteer.ActiveProfile{},
			})
			return
		}
		c.JSON(http.StatusOK, sleepSteerActiveByNamespaceResponse{
			Namespace: validNs,
			Active:    profile,
			Profiles:  []*sleepsteer.ActiveProfile{profile},
		})
		return
	}

	profiles, err := store.ListActive()
	if err != nil {
		writeSleepSteerError(c, err)
		return
	}
	if profiles == nil {
		profiles = []*sleepsteer.ActiveProfile{}
	}
	c.JSON(http.StatusOK, sleepSteerListActiveResponse{
		Profiles: profiles,
	})
}

func sleepSteerOptionDisabled(requestOpts map[string]any) bool {
	if requestOpts == nil {
		return false
	}
	if b, ok := requestOpts["sleep_steer_disable"].(bool); ok && b {
		return true
	}
	if z, ok := requestOpts["zerollama"].(map[string]any); ok {
		if b, ok := z["sleep_steer_disable"].(bool); ok && b {
			return true
		}
	}
	return false
}

func sleepSteerOptionNamespace(requestOpts map[string]any) string {
	if requestOpts != nil {
		if ns, ok := requestOpts["sleep_namespace"].(string); ok && strings.TrimSpace(ns) != "" {
			return strings.TrimSpace(ns)
		}
		if z, ok := requestOpts["zerollama"].(map[string]any); ok {
			if ns, ok := z["sleep_namespace"].(string); ok && strings.TrimSpace(ns) != "" {
				return strings.TrimSpace(ns)
			}
		}
	}
	return sleepsteer.DefaultNamespace
}

func (s *Server) injectSleepSteerOptions(model *Model, requestOpts map[string]any, opts *api.Options) error {
	if opts == nil || model == nil {
		return nil
	}

	if !sleepSteerOptionDisabled(requestOpts) {
		modelName := strings.TrimSpace(model.Name)
		shortName := strings.TrimSpace(model.ShortName)
		blobDigest := strings.TrimSpace(model.WeightBlobDigest)
		if modelName != "" || shortName != "" || blobDigest != "" {
			if store, err := s.sleepSteerStore(); err == nil && store != nil {
				ns := sleepSteerOptionNamespace(requestOpts)
				var active *sleepsteer.ActiveProfile
				if modelName != "" || blobDigest != "" {
					active, err = store.ActiveForModel(ns, modelName, blobDigest)
					if err != nil {
						return err
					}
				}
				if active == nil && shortName != "" && shortName != modelName {
					active, err = store.ActiveForModel(ns, shortName, blobDigest)
					if err != nil {
						return err
					}
				}
				if active != nil && len(active.Neurons) > 0 {
					merged, err := sleepsteer.MergeNeuronRequests(active.Neurons, opts.Neurons)
					if err != nil {
						return err
					}
					opts.Neurons = merged
				}
			}
		}
	}

	if len(opts.Neurons) > 0 && strings.TrimSpace(model.ModelPath) != "" {
		if err := applyNeuronOptions(model, opts); err != nil {
			return err
		}
	}
	return nil
}
