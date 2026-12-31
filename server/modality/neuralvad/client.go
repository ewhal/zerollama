package neuralvad

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

// ErrUnavailable means the process could not start. Callers stay on amplitude.
var ErrUnavailable = errors.New("neural vad unavailable")

// scoreTimeout is how long one chunk may wait. A miss uses amplitude.
const scoreTimeout = 40 * time.Millisecond

// Server is one python3 -m runtime.asr.vad_serve process.
type Server struct {
	proc   *loopbackproc.Process
	client *http.Client
	model  string
	python string
	pyPath string
}

var vadServeMarker = filepath.Join("runtime", "runtime", "asr", "vad_serve.py")

// Shared is the process used by every live socket.
type Shared struct {
	mu       sync.Mutex
	proc     *Server
	booting  bool
	bootDone chan struct{}
}

var defaultShared = &Shared{}

// CloseShared stops the shared neural VAD process (serve shutdown).
func CloseShared() {
	defaultShared.mu.Lock()
	proc := defaultShared.proc
	defaultShared.proc = nil
	defaultShared.mu.Unlock()
	if proc != nil {
		proc.Close()
	}
}

// NeuralVADPath is OLLAMA_NEURAL_VAD when that path is an existing file.
func NeuralVADPath() string {
	p := strings.TrimSpace(envconfig.NeuralVAD())
	if p == "" {
		return ""
	}
	st, err := os.Stat(p)
	if err != nil || st.IsDir() {
		return ""
	}
	return p
}

var sessionSeq uint64

// Attach starts the shared process when a local ONNX file is configured and
// returns a session id plus a Gate scorer. Nil score means amplitude.
func Attach() (sessionID string, score func(pcm []byte, rate int, threshold float64) (int, error)) {
	if !Available() {
		return "", nil
	}
	id := fmt.Sprintf("vad-%d", atomic.AddUint64(&sessionSeq, 1))
	sc := Scorer(id)
	if sc == nil {
		return "", nil
	}
	return id, sc
}

// Available is true when a local ONNX file is configured.
func Available() bool {
	return NeuralVADPath() != ""
}

// Score posts one PCM16 chunk. last is the last speech sample index, or -1.
func Score(ctx context.Context, session string, pcm []byte, rate int, threshold float64) (int, error) {
	return defaultShared.Score(ctx, session, pcm, rate, threshold)
}

// Reset clears recurrent state for session.
func Reset(session string) {
	defaultShared.Reset(session)
}

// Scorer returns a voicepipe-compatible function for session, or nil when
// no ONNX path is configured. Kick off the shared process in the background
// so Accept is not held for model load. A timed-out or failed score returns
// an error so the gate falls back to amplitude for that packet.
func Scorer(session string) func(pcm []byte, rate int, threshold float64) (int, error) {
	if !Available() {
		return nil
	}
	sid := strings.TrimSpace(session)
	if sid == "" {
		return nil
	}
	go func() {
		_, _ = defaultShared.ensure(context.Background())
	}()
	return func(pcm []byte, rate int, threshold float64) (int, error) {
		ctx, cancel := context.WithTimeout(context.Background(), scoreTimeout)
		defer cancel()
		return defaultShared.Score(ctx, sid, pcm, rate, threshold)
	}
}

// Score implements Shared.Score.
func (s *Shared) Score(ctx context.Context, session string, pcm []byte, rate int, threshold float64) (int, error) {
	if s == nil {
		return -1, ErrUnavailable
	}
	if rate != 8000 && rate != 16000 {
		return -1, fmt.Errorf("neural vad rate %d", rate)
	}
	proc, err := s.ensure(ctx)
	if err != nil {
		return -1, err
	}
	return proc.Score(ctx, session, pcm, rate, threshold)
}

// Reset implements Shared.Reset.
func (s *Shared) Reset(session string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	proc := s.proc
	s.mu.Unlock()
	if proc == nil || !proc.Ready() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), scoreTimeout)
	defer cancel()
	_ = proc.Reset(ctx, session)
}

func (s *Shared) ensure(ctx context.Context) (*Server, error) {
	for {
		s.mu.Lock()
		if s.booting {
			done := s.bootDone
			s.mu.Unlock()
			if done == nil {
				continue
			}
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-done:
			}
			continue
		}
		if s.proc != nil {
			proc := s.proc
			s.mu.Unlock()
			if err := proc.Wait(ctx); err != nil {
				return nil, err
			}
			if !proc.Ready() {
				return nil, ErrUnavailable
			}
			return proc, nil
		}
		path := NeuralVADPath()
		if path == "" {
			s.mu.Unlock()
			return nil, ErrUnavailable
		}
		s.booting = true
		done := make(chan struct{})
		s.bootDone = done
		s.mu.Unlock()

		proc, err := StartServer(ctx, path)
		if err == nil {
			err = proc.Wait(ctx)
		}
		if err != nil {
			if proc != nil {
				// Keep a still-loading process when the caller timed out so
				// the next score can Wait for the same boot.
				if (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) && !proc.Ready() && proc.Loading() {
					s.mu.Lock()
					s.proc = proc
					s.booting = false
					close(done)
					s.bootDone = nil
					s.mu.Unlock()
					return nil, err
				}
				proc.Close()
			}
			s.mu.Lock()
			s.booting = false
			close(done)
			s.bootDone = nil
			s.mu.Unlock()
			return nil, err
		}

		s.mu.Lock()
		s.proc = proc
		s.booting = false
		close(done)
		s.bootDone = nil
		s.mu.Unlock()
		return proc, nil
	}
}

// StartServer launches the serve module on a free loopback port.
func StartServer(ctx context.Context, modelPath string) (*Server, error) {
	_ = ctx
	modelPath = strings.TrimSpace(modelPath)
	if modelPath == "" {
		return nil, fmt.Errorf("%w: model empty", ErrUnavailable)
	}
	if st, err := os.Stat(modelPath); err != nil || st.IsDir() {
		return nil, fmt.Errorf("%w: model missing", ErrUnavailable)
	}
	python, err := lookPython()
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	pyPath := runtimePythonPath()
	if pyPath == "" {
		return nil, fmt.Errorf("%w: runtime package not found (set ZEROLLAMA_REPO)", ErrUnavailable)
	}
	s := &Server{
		proc: loopbackproc.New(loopbackproc.Config{
			Name:           "neural-vad",
			HealthTimeout:  2 * time.Minute,
			DetachStartCtx: true,
			IdleTTL:        envconfig.ModalityIdleTTL(),
		}),
		client: &http.Client{Timeout: 5 * time.Second},
		model:  modelPath,
		python: python,
		pyPath: pyPath,
	}
	if err := s.spawn(); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	loopbackproc.DefaultRegistry.Register(s.proc)
	return s, nil
}

func lookPython() (string, error) {
	return loopbackproc.LookRuntimePython(vadServeMarker)
}

func runtimePythonPath() string {
	return loopbackproc.RuntimePythonPath(vadServeMarker)
}

func (s *Server) spawn() error {
	return s.proc.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		cmd := exec.Command(s.python, "-m", "runtime.asr.vad_serve",
			"--model", s.model,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(port),
		)
		env := loopbackproc.FilterEnv(os.Environ(), "PYTHONPATH", "CUDA_VISIBLE_DEVICES")
		env = append(env, "PYTHONPATH="+s.pyPath, "CUDA_VISIBLE_DEVICES=")
		cmd.Env = env
		return cmd, nil
	})
}

// Wait blocks until ready or start failed.
func (s *Server) Wait(ctx context.Context) error {
	if s == nil {
		return ErrUnavailable
	}
	err := s.proc.Wait(ctx)
	if err == nil {
		return nil
	}
	if errors.Is(err, loopbackproc.ErrNotRunning) || errors.Is(err, loopbackproc.ErrRetired) {
		return ErrUnavailable
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return fmt.Errorf("%w: %v", ErrUnavailable, err)
}

// Ready is true when /health answered and the process is up.
func (s *Server) Ready() bool {
	if s == nil {
		return false
	}
	return s.proc.Ready()
}

// Loading is true while the child is still starting and has not failed.
func (s *Server) Loading() bool {
	if s == nil {
		return false
	}
	return s.proc.Loading()
}

// Status returns a point-in-time snapshot of the underlying process lifecycle.
func (s *Server) Status() loopbackproc.Status {
	if s == nil {
		return loopbackproc.Status{State: loopbackproc.StateRetired}
	}
	return s.proc.Status()
}

// Score posts one chunk.
func (s *Server) Score(ctx context.Context, session string, pcm []byte, rate int, threshold float64) (int, error) {
	if err := s.Wait(ctx); err != nil {
		return -1, err
	}
	base, alive, _ := s.proc.Snapshot()
	client := s.client
	if !alive {
		return -1, errors.New("neural-vad is not running")
	}
	s.proc.Touch()
	defer s.proc.Touch()
	payload, _ := json.Marshal(map[string]any{
		"session":   session,
		"rate":      rate,
		"threshold": threshold,
		"pcm":       base64.StdEncoding.EncodeToString(pcm),
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/score", bytes.NewReader(payload))
	if err != nil {
		return -1, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return -1, err
	}
	defer res.Body.Close()
	body, err := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	if err != nil {
		return -1, err
	}
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return -1, fmt.Errorf("neural-vad HTTP %d: %s", res.StatusCode, strings.TrimSpace(string(body)))
	}
	var parsed struct {
		Last  int    `json:"last"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return -1, err
	}
	if parsed.Error != "" {
		return -1, fmt.Errorf("neural-vad: %s", parsed.Error)
	}
	return parsed.Last, nil
}

// Reset clears one socket's state.
func (s *Server) Reset(ctx context.Context, session string) error {
	if err := s.Wait(ctx); err != nil {
		return err
	}
	s.proc.Touch()
	defer s.proc.Touch()
	base := s.proc.BaseURL()
	client := s.client
	payload, _ := json.Marshal(map[string]string{"session": session})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/reset", bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	io.Copy(io.Discard, res.Body)
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return fmt.Errorf("neural-vad reset HTTP %d", res.StatusCode)
	}
	return nil
}

// Close stops the process.
func (s *Server) Close() {
	if s == nil {
		return
	}
	s.proc.Close()
	loopbackproc.DefaultRegistry.Unregister(s.proc)
}

func (s *Server) stderr() string {
	return s.proc.Stderr()
}
