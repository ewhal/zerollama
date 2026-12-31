package qwen3asr

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

// ErrUnavailable means the resident process could not start. Callers use Whisper.
var ErrUnavailable = errors.New("qwen3-asr unavailable")

// ErrBusy means one clip already holds the GPU. Callers wait and retry.
// It is not a missing install.
var ErrBusy = errors.New("qwen3-asr busy")

// wedgeHealthWait is how long /health may take before a live process is
// treated as stuck. A healthy process answers on loopback in milliseconds.
const wedgeHealthWait = time.Second

// wedgeBusy is how long one clip may hold the GPU before the process is
// restarted. Speculative guesses pile up behind a call that never returns.
const wedgeBusy = 15 * time.Second

// Server is one python3 -m runtime.asr.qwen3_serve process.
type Server struct {
	proc     *loopbackproc.Process
	client   *http.Client
	reviveMu sync.Mutex
	modelDir string
	device   string
	python   string
	pyPath   string
}

var qwen3ServeMarker = filepath.Join("runtime", "runtime", "asr", "qwen3_serve.py")

// StartServer launches the serve module on a free loopback port.
func StartServer(ctx context.Context, modelDir string) (*Server, error) {
	_ = ctx // caller Wait uses the request context; load health polling is detached.
	modelDir = strings.TrimSpace(modelDir)
	if modelDir == "" {
		return nil, fmt.Errorf("%w: model directory empty", ErrUnavailable)
	}
	st, err := os.Stat(modelDir)
	if err != nil || !st.IsDir() {
		return nil, fmt.Errorf("%w: model directory missing", ErrUnavailable)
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
			Name:           "qwen3-asr",
			HealthTimeout:  10 * time.Minute,
			HealthCheck:    healthOK,
			DetachStartCtx: true,
			IdleTTL:        envconfig.ModalityIdleTTL(),
		}),
		client:   &http.Client{Timeout: 10 * time.Minute},
		modelDir: modelDir,
		device:   envconfig.Qwen3ASRDevice(),
		python:   python,
		pyPath:   pyPath,
	}
	if err := s.spawn(); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	loopbackproc.DefaultRegistry.Register(s.proc)
	return s, nil
}

func lookPython() (string, error) {
	return loopbackproc.LookRuntimePython(qwen3ServeMarker, "zerollama", "Sites/inference/zerollama")
}

func runtimePythonPath() string {
	return loopbackproc.RuntimePythonPath(qwen3ServeMarker, "zerollama", "Sites/inference/zerollama")
}

func (s *Server) spawn() error {
	return s.proc.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		args := []string{
			"-m", "runtime.asr.qwen3_serve",
			"--model", s.modelDir,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(port),
			"--device", s.device,
		}
		cmd := exec.Command(s.python, args...)
		env := loopbackproc.FilterEnv(os.Environ(), "PYTHONPATH", "CUDA_VISIBLE_DEVICES")
		env = append(env, "PYTHONPATH="+s.pyPath)
		if strings.EqualFold(s.device, "cpu") || s.device == "" {
			env = append(env, "CUDA_VISIBLE_DEVICES=")
		}
		cmd.Env = env
		return cmd, nil
	})
}

func healthOK(body []byte) bool {
	ok, _ := parseHealth(body)
	return ok
}

func parseHealth(body []byte) (ok bool, busy time.Duration) {
	var parsed struct {
		Status string `json:"status"`
		BusyMS int64  `json:"busy_ms"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return false, 0
	}
	if parsed.Status != "ok" {
		return false, 0
	}
	if parsed.BusyMS > 0 {
		busy = time.Duration(parsed.BusyMS) * time.Millisecond
	}
	return true, busy
}

// Wait blocks until the model is ready or the start failed.
func (s *Server) Wait(ctx context.Context) error {
	if s == nil {
		return ErrUnavailable
	}
	err := s.proc.Wait(ctx)
	if err == nil {
		return nil
	}
	if errors.Is(err, loopbackproc.ErrNotRunning) {
		return ErrUnavailable
	}
	if errors.Is(err, loopbackproc.ErrRetired) {
		return fmt.Errorf("qwen3-asr closed")
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	if !s.proc.EverReady() {
		return fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	return err
}

// Ready is true when /health answered and the process is still up.
func (s *Server) Ready() bool {
	if s == nil {
		return false
	}
	return s.proc.Ready() && s.proc.EverReady()
}

// Loading is true while the child is still starting and has not failed.
func (s *Server) Loading() bool {
	if s == nil || s.proc.EverReady() {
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

// Transcribe posts one WAV. language is a canonical name such as English.
func (s *Server) Transcribe(ctx context.Context, wav []byte, language string) (string, error) {
	if s == nil {
		return "", ErrUnavailable
	}
	if err := s.Wait(ctx); err != nil {
		return "", err
	}
	base, alive, _ := s.proc.Snapshot()
	if !alive {
		return "", fmt.Errorf("qwen3-asr is not running")
	}
	if err := s.reviveIfWedged(ctx); err != nil {
		return "", err
	}
	s.proc.Touch()
	defer s.proc.Touch()
	base = s.proc.BaseURL()
	return PostTranscribe(ctx, s.client, base, wav, language)
}

// reviveIfWedged restarts a process that is still running but no longer
// answering, or that has held the GPU longer than wedgeBusy. A dead process
// is left for ensure to replace.
func (s *Server) reviveIfWedged(ctx context.Context) error {
	if !s.Ready() {
		return nil
	}
	s.reviveMu.Lock()
	defer s.reviveMu.Unlock()
	if !s.Ready() {
		return nil
	}
	ok, busy := s.probeHealth(wedgeHealthWait)
	if ok && busy < wedgeBusy {
		return nil
	}
	slog.Warn("qwen3-asr wedged; restarting", "health_ok", ok, "busy", busy.String())
	return s.Restart(ctx)
}

// probeHealth calls /health. ok is false when the process does not answer.
func (s *Server) probeHealth(wait time.Duration) (ok bool, busy time.Duration) {
	base := s.proc.BaseURL()
	if base == "" || wait <= 0 {
		return false, 0
	}
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/health", nil)
	if err != nil {
		return false, 0
	}
	client := &http.Client{Timeout: wait}
	res, err := client.Do(req)
	if err != nil {
		return false, 0
	}
	defer res.Body.Close()
	body, err := io.ReadAll(io.LimitReader(res.Body, 256))
	if err != nil || res.StatusCode != http.StatusOK {
		return false, 0
	}
	return parseHealth(body)
}

// Restart stops the current process and starts another on a new port.
func (s *Server) Restart(ctx context.Context) error {
	if s == nil {
		return fmt.Errorf("qwen3-asr is not running")
	}
	if s.proc.Retired() {
		return fmt.Errorf("qwen3-asr closed")
	}
	s.proc.ResetEverReady()
	s.proc.Kill()
	if err := s.spawn(); err != nil {
		return err
	}
	return s.Wait(ctx)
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

// PostTranscribe posts multipart file + optional language to /transcribe.
func PostTranscribe(ctx context.Context, client *http.Client, baseURL string, wav []byte, language string) (string, error) {
	if client == nil {
		client = http.DefaultClient
	}
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	part, err := w.CreateFormFile("file", "clip.wav")
	if err != nil {
		return "", err
	}
	if _, err := part.Write(wav); err != nil {
		return "", err
	}
	if language = strings.TrimSpace(language); language != "" {
		if err := w.WriteField("language", language); err != nil {
			return "", err
		}
	}
	if err := w.Close(); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(baseURL, "/")+"/transcribe", &buf)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	res, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer res.Body.Close()
	body, err := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	if err != nil {
		return "", err
	}
	if res.StatusCode == http.StatusServiceUnavailable {
		return "", ErrUnavailable
	}
	if res.StatusCode == http.StatusTooManyRequests {
		return "", ErrBusy
	}
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return "", fmt.Errorf("qwen3-asr HTTP %d: %s", res.StatusCode, strings.TrimSpace(string(body)))
	}
	var parsed struct {
		Text  string `json:"text"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", fmt.Errorf("qwen3-asr response: %w", err)
	}
	if parsed.Error != "" && parsed.Text == "" {
		return "", fmt.Errorf("qwen3-asr: %s", parsed.Error)
	}
	return strings.TrimSpace(parsed.Text), nil
}
