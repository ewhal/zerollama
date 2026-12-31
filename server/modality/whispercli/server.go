package whispercli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

// ErrBadAudio means this whisper-server cannot decode a posted WAV.
// whisper.cpp before 1.9.1 treats the upload as a filename. Its error
// handler then replaces the JSON body with "Invalid request".
var ErrBadAudio = errors.New("whisper-server cannot read posted audio")

// Server is one whisper-server process for one duplex call.
// It loads the model once and posts each clip to /inference.
type Server struct {
	proc   *loopbackproc.Process
	client *http.Client
	bin    string
	model  string
}

// StartServer launches bin with the model on a free loopback port and --no-gpu.
// It returns as soon as the process starts. Wait until Ready or Wait returns.
func StartServer(ctx context.Context, bin, modelPath string) (*Server, error) {
	bin = strings.TrimSpace(bin)
	modelPath = strings.TrimSpace(modelPath)
	if bin == "" {
		return nil, fmt.Errorf("whisper-server binary is empty")
	}
	if modelPath == "" {
		return nil, fmt.Errorf("whisper model path is empty")
	}
	s := &Server{
		proc: loopbackproc.New(loopbackproc.Config{
			Name:          "whisper-server",
			HealthTimeout: 2 * time.Minute,
			IdleTTL:       envconfig.ModalityIdleTTL(),
		}),
		client: &http.Client{Timeout: 10 * time.Minute},
		bin:    bin,
		model:  modelPath,
	}
	if err := s.spawn(ctx); err != nil {
		return nil, err
	}
	loopbackproc.DefaultRegistry.Register(s.proc)
	return s, nil
}

func (s *Server) spawn(ctx context.Context) error {
	return s.proc.Start(ctx, func(port int) (*exec.Cmd, error) {
		args := []string{
			"-m", s.model,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(port),
			"--no-gpu",
		}
		return exec.Command(s.bin, args...), nil
	})
}

// Wait blocks until the model is ready or the start failed.
func (s *Server) Wait(ctx context.Context) error {
	if s == nil {
		return fmt.Errorf("whisper-server is not running")
	}
	err := s.proc.Wait(ctx)
	if errors.Is(err, loopbackproc.ErrNotRunning) {
		return fmt.Errorf("whisper-server is not running")
	}
	if errors.Is(err, loopbackproc.ErrRetired) {
		return fmt.Errorf("whisper-server retired")
	}
	return err
}

// Ready is true when the process answered /health and has not been retired.
func (s *Server) Ready() bool {
	if s == nil {
		return false
	}
	return s.proc.Ready()
}

// Retired is true after a binary that cannot read a posted WAV.
func (s *Server) Retired() bool {
	if s == nil {
		return true
	}
	return s.proc.Retired()
}

// Status returns a point-in-time snapshot of the underlying process lifecycle.
func (s *Server) Status() loopbackproc.Status {
	if s == nil {
		return loopbackproc.Status{State: loopbackproc.StateRetired}
	}
	return s.proc.Status()
}

// Transcribe posts one WAV to /inference.
func (s *Server) Transcribe(ctx context.Context, wav []byte, language string) (string, error) {
	if s == nil {
		return "", fmt.Errorf("whisper-server is not running")
	}
	if err := s.Wait(ctx); err != nil {
		return "", err
	}
	base, alive, retired := s.proc.Snapshot()
	if retired {
		return "", fmt.Errorf("whisper-server retired")
	}
	if !alive {
		return "", fmt.Errorf("whisper-server is not running")
	}
	s.proc.Touch()
	text, err := PostInference(ctx, s.client, base, wav, language)
	if errors.Is(err, ErrBadAudio) {
		s.retire()
		return "", err
	}
	if err != nil && isDeadConn(err) {
		s.markDown(err)
		return "", err
	}
	s.proc.Touch()
	return text, err
}

// Restart stops the current process and starts another on a new port.
func (s *Server) Restart(ctx context.Context) error {
	if s == nil {
		return fmt.Errorf("whisper-server is not running")
	}
	if s.proc.Retired() {
		return fmt.Errorf("whisper-server retired")
	}
	s.proc.Kill()
	return s.spawn(ctx)
}

// Close stops the process and marks it retired.
func (s *Server) Close() {
	if s == nil {
		return
	}
	s.proc.Close()
	loopbackproc.DefaultRegistry.Unregister(s.proc)
}

func (s *Server) retire() {
	s.Close()
}

func (s *Server) markDown(err error) {
	s.proc.MarkDown(err)
}

func (s *Server) stderr() string {
	return s.proc.Stderr()
}

func healthOK(body []byte) bool {
	return loopbackproc.StatusOKHealthCheck(body)
}

func isDeadConn(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "connection reset") ||
		errors.Is(err, io.EOF)
}

// PostInference posts one clip to a whisper-server /inference endpoint.
func PostInference(ctx context.Context, client *http.Client, baseURL string, wav []byte, language string) (string, error) {
	if client == nil {
		client = http.DefaultClient
	}
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	part, err := w.CreateFormFile("file", "clip.wav")
	if err != nil {
		return "", err
	}
	if _, err := part.Write(wav); err != nil {
		return "", err
	}
	fields := map[string]string{
		"response_format": "json",
		"beam_size":       "1",
		"best_of":         "1",
		"no_timestamps":   "true",
	}
	if language = strings.TrimSpace(language); language != "" {
		fields["language"] = language
	}
	for k, v := range fields {
		if err := w.WriteField(k, v); err != nil {
			return "", err
		}
	}
	if err := w.Close(); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(baseURL, "/")+"/inference", &body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	res, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(res.Body, 4<<20))
	if err != nil {
		return "", err
	}
	// whisper-server's error_handler replaces a 400 JSON body with "Invalid request".
	if res.StatusCode == http.StatusBadRequest {
		return "", ErrBadAudio
	}
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return "", fmt.Errorf("whisper-server: HTTP %d: %s", res.StatusCode, strings.TrimSpace(string(raw)))
	}
	var parsed struct {
		Text  string `json:"text"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("whisper-server: %w: %s", err, strings.TrimSpace(string(raw)))
	}
	if parsed.Error != "" {
		if strings.Contains(parsed.Error, "failed to read audio data") {
			return "", ErrBadAudio
		}
		return "", fmt.Errorf("whisper-server: %s", parsed.Error)
	}
	return strings.TrimSpace(parsed.Text), nil
}

// LookServer returns bin when it is executable, otherwise empty.
// A bare name uses PATH. A path with a separator is checked as written.
func LookServer(bin string) string {
	bin = strings.TrimSpace(bin)
	if bin == "" {
		return ""
	}
	if filepath.Base(bin) != bin {
		info, err := os.Stat(bin)
		if err != nil || info.IsDir() {
			return ""
		}
		return bin
	}
	path, err := exec.LookPath(bin)
	if err != nil {
		return ""
	}
	return path
}
