package loopbackproc

import (
	"sort"
	"sync"
)

// Registry tracks active loopback sidecar processes so status and health
// surfaces can snapshot them safely without knowing each modality package.
type Registry struct {
	mu    sync.RWMutex
	procs map[*Process]struct{}
}

// NewRegistry creates an empty process Registry.
func NewRegistry() *Registry {
	return &Registry{
		procs: make(map[*Process]struct{}),
	}
}

// DefaultRegistry is the process-wide registry populated by modality sidecars
// (whispercli, qwen3asr, kokoro, neuralvad) on StartServer and cleared on Close.
var DefaultRegistry = NewRegistry()

// Register adds p to the registry. Registering nil or an already-registered
// process is a no-op.
func (r *Registry) Register(p *Process) {
	if r == nil || p == nil {
		return
	}
	r.mu.Lock()
	if r.procs == nil {
		r.procs = make(map[*Process]struct{})
	}
	r.procs[p] = struct{}{}
	r.mu.Unlock()
}

// Unregister removes p from the registry. Unregistering nil or an unknown
// process is a no-op.
func (r *Registry) Unregister(p *Process) {
	if r == nil || p == nil {
		return
	}
	r.mu.Lock()
	delete(r.procs, p)
	r.mu.Unlock()
}

// Snapshots returns point-in-time Status snapshots for all registered
// processes, sorted deterministically by Name then BaseURL.
func (r *Registry) Snapshots() []Status {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	procs := make([]*Process, 0, len(r.procs))
	for p := range r.procs {
		procs = append(procs, p)
	}
	r.mu.RUnlock()

	out := make([]Status, 0, len(procs))
	for _, p := range procs {
		out = append(out, p.Status())
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Name != out[j].Name {
			return out[i].Name < out[j].Name
		}
		if out[i].BaseURL != out[j].BaseURL {
			return out[i].BaseURL < out[j].BaseURL
		}
		if out[i].PID != out[j].PID {
			return out[i].PID < out[j].PID
		}
		return out[i].Generation < out[j].Generation
	})
	return out
}
