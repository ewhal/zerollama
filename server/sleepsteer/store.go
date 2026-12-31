package sleepsteer

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
)

var (
	namespaceRe = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`)
	cycleIDRe   = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`)
)

// Store is a thread-safe, durable filesystem store for Neural Sleep Steering
// cycles and active profiles, rooted at <modelsDir>/sleep-steer.
type Store struct {
	mu      sync.RWMutex
	rootDir string
}

// NewStore opens or creates a sleep-steering store rooted at rootDir.
func NewStore(rootDir string) (*Store, error) {
	root := strings.TrimSpace(rootDir)
	if root == "" {
		return nil, fmt.Errorf("%w: rootDir is required", ErrInvalidRequest)
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, fmt.Errorf("create sleepsteer store root: %w", err)
	}
	return &Store{rootDir: root}, nil
}

// ValidateNamespace normalizes an empty namespace to DefaultNamespace and
// rejects any namespace that does not match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$.
func ValidateNamespace(namespace string) (string, error) {
	if namespace == "" {
		return DefaultNamespace, nil
	}
	if !namespaceRe.MatchString(namespace) {
		return "", fmt.Errorf("%w: %q must match %s", ErrInvalidNamespace, namespace, namespaceRe.String())
	}
	return namespace, nil
}

func validateCycleID(cycleID string) error {
	if !cycleIDRe.MatchString(cycleID) {
		return fmt.Errorf("%w: %q must match %s", ErrInvalidCycleID, cycleID, cycleIDRe.String())
	}
	return nil
}

func (s *Store) namespaceDir(ns string) string {
	return filepath.Join(s.rootDir, ns)
}

func (s *Store) cyclesDir(ns string) string {
	return filepath.Join(s.rootDir, ns, "cycles")
}

func (s *Store) cyclePath(ns, cycleID string) string {
	return filepath.Join(s.rootDir, ns, "cycles", cycleID+".json")
}

func (s *Store) activePath(ns string) string {
	return filepath.Join(s.rootDir, ns, "active.json")
}

// writeJSONAtomic writes v as formatted JSON to a temp file in the target
// directory, syncs it, and atomically renames it into place.
func writeJSONAtomic(path string, v any) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')

	tmp, err := os.CreateTemp(dir, ".tmp-*.json")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func readJSONFile[T any](path string) (*T, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out T
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func normalizeAndValidateNeurons(reqs []api.NeuronPushRequest) ([]api.NeuronPushRequest, error) {
	if len(reqs) == 0 {
		return nil, fmt.Errorf("%w: neurons must be non-empty", ErrInvalidRequest)
	}
	if len(reqs) > api.MaxNeuronPushes {
		return nil, fmt.Errorf("%w: neurons has %d entries; max is %d", ErrInvalidRequest, len(reqs), api.MaxNeuronPushes)
	}

	// Validate each entry for finite floats, valid addressing, and api.ParseNeuronPushes contract.
	for i, r := range reqs {
		if r.Raw != nil && (math.IsNaN(float64(*r.Raw)) || math.IsInf(float64(*r.Raw), 0)) {
			return nil, fmt.Errorf("%w: neurons[%d]: raw must be finite", ErrInvalidRequest, i)
		}
		if r.Dose != nil && (math.IsNaN(float64(*r.Dose)) || math.IsInf(float64(*r.Dose), 0)) {
			return nil, fmt.Errorf("%w: neurons[%d]: dose must be finite", ErrInvalidRequest, i)
		}
		if r.Layer != nil && *r.Layer < 0 {
			return nil, fmt.Errorf("%w: neurons[%d]: layer must be non-negative", ErrInvalidRequest, i)
		}
		if r.N != nil && *r.N < 0 {
			return nil, fmt.Errorf("%w: neurons[%d]: n must be non-negative", ErrInvalidRequest, i)
		}
		if r.Expert != nil && *r.Expert < api.ExpertShared {
			return nil, fmt.Errorf("%w: neurons[%d]: expert must be >= %d", ErrInvalidRequest, i, api.ExpertShared)
		}
		id := strings.TrimSpace(r.ID)
		if id != "" {
			if _, _, _, err := api.ParseNeuronAddress(id); err != nil {
				return nil, fmt.Errorf("%w: neurons[%d]: %v", ErrInvalidRequest, i, err)
			}
		} else {
			if r.Layer == nil || r.N == nil {
				return nil, fmt.Errorf("%w: neurons[%d]: layer and n are required when id is omitted", ErrInvalidRequest, i)
			}
			if r.Raw == nil && r.Dose == nil {
				return nil, fmt.Errorf("%w: neurons[%d]: raw or dose is required when id is omitted", ErrInvalidRequest, i)
			}
		}
	}

	cloned := cloneNeuronRequests(reqs)
	for i := range cloned {
		cloned[i].ID = strings.TrimSpace(cloned[i].ID)
	}
	parsed, err := api.ParseNeuronPushes(cloned)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidRequest, err)
	}
	if len(parsed) == 0 {
		return nil, fmt.Errorf("%w: neurons contains only no-op entries", ErrInvalidRequest)
	}
	return cloneNeuronRequests(parsed), nil
}

func intPtrEqual(a, b *int) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func float32PtrEqual(a, b *float32) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func neuronRequestsEqual(a, b []api.NeuronPushRequest) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !intPtrEqual(a[i].Layer, b[i].Layer) ||
			!intPtrEqual(a[i].Expert, b[i].Expert) ||
			!intPtrEqual(a[i].N, b[i].N) ||
			!float32PtrEqual(a[i].Raw, b[i].Raw) ||
			!float32PtrEqual(a[i].Dose, b[i].Dose) ||
			a[i].ID != b[i].ID ||
			a[i].Mode != b[i].Mode ||
			a[i].DoseUnit != b[i].DoseUnit {
			return false
		}
	}
	return true
}

func cycleMatchesNormalizedRequest(c *Cycle, req CreateCycleRequest, neurons []api.NeuronPushRequest) bool {
	return c.ParentCycleID == req.ParentCycleID &&
		c.ModelName == req.ModelName &&
		c.BlobDigest == req.BlobDigest &&
		c.Fingerprint == req.Fingerprint &&
		c.Source == req.Source &&
		c.Notes == req.Notes &&
		neuronRequestsEqual(c.Neurons, neurons)
}

func newCycleID(now time.Time) (string, error) {
	var b [6]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return fmt.Sprintf("cyc_%d_%s", now.UnixNano(), hex.EncodeToString(b[:])), nil
}

func (s *Store) loadCycleLocked(ns, cycleID string) (*Cycle, error) {
	c, err := readJSONFile[Cycle](s.cyclePath(ns, cycleID))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, ErrNotFound
		}
		return nil, err
	}
	return c, nil
}

func (s *Store) listCyclesLocked(ns string) ([]*Cycle, error) {
	entries, err := os.ReadDir(s.cyclesDir(ns))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []*Cycle{}, nil
		}
		return nil, err
	}
	cycles := make([]*Cycle, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasPrefix(name, ".") || !strings.HasSuffix(name, ".json") {
			continue
		}
		c, err := readJSONFile[Cycle](filepath.Join(s.cyclesDir(ns), name))
		if err != nil {
			return nil, fmt.Errorf("read cycle %s: %w", name, err)
		}
		cycles = append(cycles, c)
	}
	sort.Slice(cycles, func(i, j int) bool {
		if !cycles[i].CreatedAt.Equal(cycles[j].CreatedAt) {
			return cycles[i].CreatedAt.After(cycles[j].CreatedAt)
		}
		return cycles[i].CycleID > cycles[j].CycleID
	})
	return cycles, nil
}

func (s *Store) loadActiveLocked(ns string) (*ActiveProfile, error) {
	p, err := readJSONFile[ActiveProfile](s.activePath(ns))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	return p, nil
}

// CreateCycle validates, checks idempotency and parent lineage, and atomically
// persists a new candidate steering cycle. The boolean return value is true when
// an existing cycle matched req.IdempotencyKey with an identical payload.
func (s *Store) CreateCycle(req CreateCycleRequest) (*Cycle, bool, error) {
	ns, err := ValidateNamespace(req.Namespace)
	if err != nil {
		return nil, false, err
	}

	norm := CreateCycleRequest{
		Namespace:      ns,
		IdempotencyKey: strings.TrimSpace(req.IdempotencyKey),
		ParentCycleID:  strings.TrimSpace(req.ParentCycleID),
		ModelName:      strings.TrimSpace(req.ModelName),
		BlobDigest:     strings.TrimSpace(req.BlobDigest),
		Fingerprint:    req.Fingerprint,
		Source:         strings.TrimSpace(req.Source),
		Notes:          strings.TrimSpace(req.Notes),
	}
	if norm.ModelName == "" {
		return nil, false, fmt.Errorf("%w: model_name is required", ErrInvalidRequest)
	}
	if norm.ParentCycleID != "" {
		if err := validateCycleID(norm.ParentCycleID); err != nil {
			return nil, false, err
		}
	}

	neurons, err := normalizeAndValidateNeurons(req.Neurons)
	if err != nil {
		return nil, false, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if norm.IdempotencyKey != "" {
		existingCycles, err := s.listCyclesLocked(ns)
		if err != nil {
			return nil, false, err
		}
		for _, existing := range existingCycles {
			if existing.IdempotencyKey == norm.IdempotencyKey {
				if cycleMatchesNormalizedRequest(existing, norm, neurons) {
					return cloneCycle(existing), true, nil
				}
				return nil, false, fmt.Errorf("%w: idempotency key %q already used with different payload", ErrIdempotencyConflict, norm.IdempotencyKey)
			}
		}
	}

	if norm.ParentCycleID != "" {
		parent, err := s.loadCycleLocked(ns, norm.ParentCycleID)
		if err != nil {
			if errors.Is(err, ErrNotFound) {
				return nil, false, fmt.Errorf("parent cycle %q: %w", norm.ParentCycleID, ErrNotFound)
			}
			return nil, false, err
		}
		if parent.ModelName != norm.ModelName {
			return nil, false, fmt.Errorf("%w: parent cycle %q model %q does not match %q", ErrInvalidRequest, norm.ParentCycleID, parent.ModelName, norm.ModelName)
		}
		if parent.BlobDigest != "" && norm.BlobDigest != "" && parent.BlobDigest != norm.BlobDigest {
			return nil, false, fmt.Errorf("%w: parent cycle %q blob_digest %q does not match %q", ErrInvalidRequest, norm.ParentCycleID, parent.BlobDigest, norm.BlobDigest)
		}
	}

	now := time.Now().UTC()
	cycleID, err := newCycleID(now)
	if err != nil {
		return nil, false, fmt.Errorf("generate cycle id: %w", err)
	}

	c := &Cycle{
		CycleID:        cycleID,
		Namespace:      ns,
		IdempotencyKey: norm.IdempotencyKey,
		ParentCycleID:  norm.ParentCycleID,
		ModelName:      norm.ModelName,
		BlobDigest:     norm.BlobDigest,
		Fingerprint:    norm.Fingerprint,
		Status:         StatusCandidate,
		Source:         norm.Source,
		Notes:          norm.Notes,
		Neurons:        neurons,
		CreatedAt:      now,
		UpdatedAt:      now,
	}

	if err := writeJSONAtomic(s.cyclePath(ns, cycleID), c); err != nil {
		return nil, false, fmt.Errorf("persist cycle: %w", err)
	}
	return cloneCycle(c), false, nil
}

// GetCycle loads a cycle by namespace and cycleID. Returns ErrNotFound when missing.
func (s *Store) GetCycle(namespace, cycleID string) (*Cycle, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}
	if err := validateCycleID(cycleID); err != nil {
		return nil, err
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	c, err := s.loadCycleLocked(ns, cycleID)
	if err != nil {
		return nil, err
	}
	return cloneCycle(c), nil
}

// ListCycles returns all cycles in namespace sorted newest-first by CreatedAt,
// breaking ties by CycleID descending.
func (s *Store) ListCycles(namespace string) ([]*Cycle, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	cycles, err := s.listCyclesLocked(ns)
	if err != nil {
		return nil, err
	}
	out := make([]*Cycle, len(cycles))
	for i, c := range cycles {
		out[i] = cloneCycle(c)
	}
	return out, nil
}

// RecordAssessment attaches an AssessmentReport to a cycle, transitions its
// status to StatusAssessed (when Passed) or StatusFailed (when !Passed), and
// persists the updated cycle atomically.
func (s *Store) RecordAssessment(namespace, cycleID string, report AssessmentReport) (*Cycle, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}
	if err := validateCycleID(cycleID); err != nil {
		return nil, err
	}
	if err := validateReportFinite(report); err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	c, err := s.loadCycleLocked(ns, cycleID)
	if err != nil {
		return nil, err
	}

	now := time.Now().UTC()
	rep := cloneAssessmentReport(&report)
	if rep.AssessedAt.IsZero() {
		rep.AssessedAt = now
	}
	c.Assessment = rep
	if rep.Passed {
		c.Status = StatusAssessed
	} else {
		c.Status = StatusFailed
	}
	c.UpdatedAt = now

	if err := writeJSONAtomic(s.cyclePath(ns, cycleID), c); err != nil {
		return nil, fmt.Errorf("persist cycle assessment: %w", err)
	}
	return cloneCycle(c), nil
}

func pushPreviousCycleID(prev []string, id string) []string {
	if id == "" {
		return prev
	}
	out := append([]string(nil), prev...)
	out = append(out, id)
	if len(out) > MaxPreviousCycleIDs {
		out = out[len(out)-MaxPreviousCycleIDs:]
	}
	return out
}

// Activate promotes cycleID to be the active steering profile for namespace.
// Unless force is true, the cycle must have a passing assessment.
func (s *Store) Activate(namespace, cycleID string, force bool) (*ActiveProfile, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}
	if err := validateCycleID(cycleID); err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	c, err := s.loadCycleLocked(ns, cycleID)
	if err != nil {
		return nil, err
	}

	if !force {
		if c.Assessment == nil {
			return nil, ErrAssessmentRequired
		}
		if !c.Assessment.Passed {
			return nil, ErrAssessmentFailed
		}
	}

	existing, err := s.loadActiveLocked(ns)
	if err != nil {
		return nil, err
	}

	var prev []string
	if existing != nil {
		prev = append([]string(nil), existing.PreviousCycleIDs...)
		if existing.ActiveCycleID != "" && existing.ActiveCycleID != c.CycleID {
			prev = pushPreviousCycleID(prev, existing.ActiveCycleID)
		}
	}

	now := time.Now().UTC()
	c.Status = StatusActive
	c.UpdatedAt = now
	if err := writeJSONAtomic(s.cyclePath(ns, cycleID), c); err != nil {
		return nil, fmt.Errorf("persist activated cycle: %w", err)
	}

	profile := &ActiveProfile{
		Namespace:        ns,
		ActiveCycleID:    c.CycleID,
		ModelName:        c.ModelName,
		BlobDigest:       c.BlobDigest,
		Fingerprint:      c.Fingerprint,
		Neurons:          cloneNeuronRequests(c.Neurons),
		PreviousCycleIDs: prev,
		ActivatedAt:      now,
		Forced:           force,
	}
	if err := writeJSONAtomic(s.activePath(ns), profile); err != nil {
		return nil, fmt.Errorf("persist active profile: %w", err)
	}
	return cloneActiveProfile(profile), nil
}

// Rollback reverts the active steering profile in namespace to the most recent
// previous cycle, or clears active steering if no previous cycle remains.
// The rolled-back cycle is marked StatusRolledBack.
func (s *Store) Rollback(namespace string) (*ActiveProfile, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	existing, err := s.loadActiveLocked(ns)
	if err != nil {
		return nil, err
	}
	if existing == nil || existing.ActiveCycleID == "" {
		return nil, ErrNothingToRollback
	}

	now := time.Now().UTC()

	// Pre-load the previous target before mutating anything if one exists.
	var prevCycle *Cycle
	var remainingPrev []string
	if len(existing.PreviousCycleIDs) > 0 {
		prevID := existing.PreviousCycleIDs[len(existing.PreviousCycleIDs)-1]
		remainingPrev = append([]string(nil), existing.PreviousCycleIDs[:len(existing.PreviousCycleIDs)-1]...)
		prevCycle, err = s.loadCycleLocked(ns, prevID)
		if err != nil {
			return nil, fmt.Errorf("load previous cycle %q: %w", prevID, err)
		}
	}

	// Mark the outgoing active cycle as rolled back.
	if cur, err := s.loadCycleLocked(ns, existing.ActiveCycleID); err == nil {
		cur.Status = StatusRolledBack
		cur.UpdatedAt = now
		if err := writeJSONAtomic(s.cyclePath(ns, cur.CycleID), cur); err != nil {
			return nil, fmt.Errorf("persist rolled-back cycle: %w", err)
		}
	} else if !errors.Is(err, ErrNotFound) {
		return nil, err
	}

	if prevCycle == nil {
		cleared := &ActiveProfile{
			Namespace: ns,
		}
		if err := writeJSONAtomic(s.activePath(ns), cleared); err != nil {
			return nil, fmt.Errorf("persist cleared active profile: %w", err)
		}
		return cloneActiveProfile(cleared), nil
	}

	prevCycle.Status = StatusActive
	prevCycle.UpdatedAt = now
	if err := writeJSONAtomic(s.cyclePath(ns, prevCycle.CycleID), prevCycle); err != nil {
		return nil, fmt.Errorf("persist restored cycle: %w", err)
	}

	restored := &ActiveProfile{
		Namespace:        ns,
		ActiveCycleID:    prevCycle.CycleID,
		ModelName:        prevCycle.ModelName,
		BlobDigest:       prevCycle.BlobDigest,
		Fingerprint:      prevCycle.Fingerprint,
		Neurons:          cloneNeuronRequests(prevCycle.Neurons),
		PreviousCycleIDs: remainingPrev,
		ActivatedAt:      now,
	}
	if err := writeJSONAtomic(s.activePath(ns), restored); err != nil {
		return nil, fmt.Errorf("persist restored active profile: %w", err)
	}
	return cloneActiveProfile(restored), nil
}

// ResetFastMemory clears the active steering profile for namespace (e.g., after
// slow weight consolidation), recording reason and preserving previous cycle
// history cleanly.
func (s *Store) ResetFastMemory(namespace, reason string) (*ActiveProfile, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	existing, err := s.loadActiveLocked(ns)
	if err != nil {
		return nil, err
	}

	var prev []string
	if existing != nil {
		prev = append([]string(nil), existing.PreviousCycleIDs...)
		if existing.ActiveCycleID != "" {
			prev = pushPreviousCycleID(prev, existing.ActiveCycleID)
		}
	}

	reset := &ActiveProfile{
		Namespace:        ns,
		PreviousCycleIDs: prev,
		ResetReason:      strings.TrimSpace(reason),
	}
	if err := writeJSONAtomic(s.activePath(ns), reset); err != nil {
		return nil, fmt.Errorf("persist reset active profile: %w", err)
	}
	return cloneActiveProfile(reset), nil
}

// GetActive returns the active steering profile for namespace, or (nil, nil)
// when no active steering is currently set.
func (s *Store) GetActive(namespace string) (*ActiveProfile, error) {
	ns, err := ValidateNamespace(namespace)
	if err != nil {
		return nil, err
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	p, err := s.loadActiveLocked(ns)
	if err != nil {
		return nil, err
	}
	if p == nil || p.ActiveCycleID == "" {
		return nil, nil
	}
	return cloneActiveProfile(p), nil
}

func (s *Store) listActiveLocked() ([]*ActiveProfile, error) {
	entries, err := os.ReadDir(s.rootDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []*ActiveProfile{}, nil
		}
		return nil, err
	}
	profiles := make([]*ActiveProfile, 0)
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		ns := entry.Name()
		if !namespaceRe.MatchString(ns) {
			continue
		}
		p, err := s.loadActiveLocked(ns)
		if err != nil {
			return nil, fmt.Errorf("read active profile for %q: %w", ns, err)
		}
		if p == nil || p.ActiveCycleID == "" {
			continue
		}
		profiles = append(profiles, p)
	}
	sort.Slice(profiles, func(i, j int) bool {
		return profiles[i].Namespace < profiles[j].Namespace
	})
	return profiles, nil
}

// ListActive returns all currently active profiles across namespaces sorted by
// Namespace ascending.
func (s *Store) ListActive() ([]*ActiveProfile, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	profiles, err := s.listActiveLocked()
	if err != nil {
		return nil, err
	}
	out := make([]*ActiveProfile, len(profiles))
	for i, p := range profiles {
		out[i] = cloneActiveProfile(p)
	}
	return out, nil
}

// ActiveForModel returns the active profile applicable to (modelName, blobDigest).
//
// When namespace is non-empty, only that namespace's active profile is checked.
// When namespace is empty, active profiles across namespaces are searched for a
// matching blobDigest or modelName (preferring exact blobDigest matches, then
// DefaultNamespace, then lexicographical Namespace order).
//
// If both the profile and caller specify a non-empty BlobDigest and they differ,
// nil is returned so steering vectors never apply to a different GGUF blob.
func (s *Store) ActiveForModel(namespace, modelName, blobDigest string) (*ActiveProfile, error) {
	modelName = strings.TrimSpace(modelName)
	blobDigest = strings.TrimSpace(blobDigest)

	if namespace != "" {
		ns, err := ValidateNamespace(namespace)
		if err != nil {
			return nil, err
		}

		s.mu.RLock()
		defer s.mu.RUnlock()

		p, err := s.loadActiveLocked(ns)
		if err != nil {
			return nil, err
		}
		if p == nil || p.ActiveCycleID == "" {
			return nil, nil
		}
		if p.BlobDigest != "" && blobDigest != "" && p.BlobDigest != blobDigest {
			return nil, nil
		}
		if blobDigest != "" && p.BlobDigest == blobDigest {
			return cloneActiveProfile(p), nil
		}
		if modelName != "" && p.ModelName != "" && p.ModelName != modelName {
			return nil, nil
		}
		return cloneActiveProfile(p), nil
	}

	if modelName == "" && blobDigest == "" {
		return nil, nil
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	profiles, err := s.listActiveLocked()
	if err != nil {
		return nil, err
	}

	var blobMatch *ActiveProfile
	var modelMatch *ActiveProfile
	for _, p := range profiles {
		if p.BlobDigest != "" && blobDigest != "" && p.BlobDigest != blobDigest {
			continue
		}
		if blobDigest != "" && p.BlobDigest == blobDigest {
			if blobMatch == nil || p.Namespace == DefaultNamespace {
				blobMatch = p
			}
			continue
		}
		if modelName != "" && p.ModelName == modelName {
			if modelMatch == nil || p.Namespace == DefaultNamespace {
				modelMatch = p
			}
		}
	}
	if blobMatch != nil {
		return cloneActiveProfile(blobMatch), nil
	}
	if modelMatch != nil {
		return cloneActiveProfile(modelMatch), nil
	}
	return nil, nil
}
