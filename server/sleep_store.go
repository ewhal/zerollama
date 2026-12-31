package server

// Experimental sleep cycles are durable; the training/defer queues are not.
// A cycle never changes an active model or consumes its input snapshot.
import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sync"
	"time"

	"github.com/google/uuid"
)

var (
	errSleepDisabled = errors.New("sleep is disabled; set ZEROLLAMA_SLEEP=1 for manual lab cycles")
	errSleepConflict = errors.New("sleep cycle conflict")
	sleepNamespace   = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,63}$`)
	sleepRevision    = regexp.MustCompile(`^[a-f0-9]{40}$`)
	sleepModel       = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$`)
)

type sleepExample struct {
	SourceID string `json:"source_id"`
	Prompt   string `json:"prompt"`
	Response string `json:"response"`
}

type sleepRequest struct {
	Recipe            string         `json:"recipe,omitempty"`
	DistillMaxTokens  int            `json:"distill_max_tokens,omitempty"`
	DistillWeight     float64        `json:"distill_weight,omitempty"`
	LearningRate      *float64       `json:"learning_rate,omitempty"`
	TeacherContext    string         `json:"teacher_context,omitempty"`
	Namespace         string         `json:"namespace"`
	IdempotencyKey    string         `json:"idempotency_key"`
	Approved          bool           `json:"approved"`
	ModelName         string         `json:"model_name"`
	Revision          string         `json:"revision"`
	ParentCycle       string         `json:"parent_cycle,omitempty"`
	Examples          []sleepExample `json:"examples"`
	RetentionExamples []sleepExample `json:"retention_examples,omitempty"`
	MaxSteps          int            `json:"max_steps"`
	MaxLength         int            `json:"max_length"`
	MaxExamples       int            `json:"max_examples"`
	Seed              int            `json:"seed"`
	UseQlora          bool           `json:"use_qlora"`
	ExportGGUF        bool           `json:"export_gguf"`
	ExportQuant       string         `json:"export_quant,omitempty"`

	RetentionObjective string   `json:"retention_objective,omitempty"`
	RetentionWeight    *float64 `json:"retention_weight,omitempty"`
}

type sleepCycle struct {
	ID          string          `json:"id"`
	Request     sleepRequest    `json:"request"`
	RequestHash string          `json:"request_hash"`
	CreatedAt   time.Time       `json:"created_at"`
	JobID       string          `json:"job_id,omitempty"`
	Queued      bool            `json:"queued"`
	State       string          `json:"state"`
	Error       string          `json:"error,omitempty"`
	Result      json.RawMessage `json:"result,omitempty"`
	Replay      []sleepExample  `json:"replay"`
}

type sleepCycleStore struct {
	mu   sync.Mutex
	root string
}

func newSleepCycleStore(root string) (*sleepCycleStore, error) {
	if err := os.MkdirAll(root, 0700); err != nil {
		return nil, err
	}
	st := &sleepCycleStore{root: root}
	// A new server cannot recover the old in-memory queues. Preserve completed
	// worker outcomes; mark unknown work interrupted without automatic resubmit.
	paths, err := filepath.Glob(filepath.Join(root, "*", "*", "cycle.json"))
	if err != nil {
		return nil, err
	}
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		var c sleepCycle
		if err = json.Unmarshal(raw, &c); err != nil {
			return nil, fmt.Errorf("sleep manifest %s: %w", path, err)
		}
		if !validSleepID(c.ID) || !sleepNamespace.MatchString(c.Request.Namespace) {
			return nil, errors.New("invalid sleep manifest identity")
		}
		if err = st.refreshOutcome(&c); err != nil {
			return nil, err
		}
		if c.State == "queued" || c.State == "submitting" {
			c.State, c.Error = "interrupted", "server restarted before a durable worker outcome; submit a new idempotency key to retry"
			if err = st.save(&c); err != nil {
				return nil, err
			}
		}
	}
	return st, nil
}

func validSleepID(id string) bool {
	parsed, err := uuid.Parse(id)
	return err == nil && parsed.String() == id
}
func (st *sleepCycleStore) dir(ns, id string) string { return filepath.Join(st.root, ns, id) }
func (st *sleepCycleStore) load(ns, id string) (*sleepCycle, error) {
	if !sleepNamespace.MatchString(ns) || !validSleepID(id) {
		return nil, fmt.Errorf("%w: invalid namespace or cycle ID", errTrainingInput)
	}
	raw, err := os.ReadFile(filepath.Join(st.dir(ns, id), "cycle.json"))
	if err != nil {
		return nil, err
	}
	var c sleepCycle
	if err = json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	if c.ID != id || c.Request.Namespace != ns {
		return nil, errors.New("sleep manifest identity mismatch")
	}
	if err = st.refreshOutcome(&c); err != nil {
		return nil, err
	}
	return &c, nil
}

func (st *sleepCycleStore) save(c *sleepCycle) error {
	if c.State != "queued" && c.State != "submitting" {
		c.Queued = false
	}
	dir := st.dir(c.Request.Namespace, c.ID)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".cycle-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err = f.Write(raw); err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err = os.Rename(f.Name(), filepath.Join(dir, "cycle.json")); err != nil {
		return err
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}

func (st *sleepCycleStore) refreshOutcome(c *sleepCycle) error {
	if c.State != "queued" && c.State != "submitting" {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(st.dir(c.Request.Namespace, c.ID), "outcome.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var out struct {
		Status  string `json:"status"`
		Error   string `json:"error"`
		CycleID string `json:"cycle_id"`
	}
	if err = json.Unmarshal(raw, &out); err != nil {
		return err
	}
	if out.CycleID != c.ID {
		return errors.New("sleep outcome identity mismatch")
	}
	c.State = "failed"
	if out.Status == "ok" {
		c.State = "candidate"
	}
	c.Error, c.Result = out.Error, raw
	return st.save(c)
}

func sleepHash(v any) string {
	raw, _ := json.Marshal(v)
	h := sha256.Sum256(raw)
	return hex.EncodeToString(h[:])
}
