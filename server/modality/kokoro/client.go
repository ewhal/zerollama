package kokoro

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

// ErrUnavailable means the process could not start.
var ErrUnavailable = errors.New("kokoro unavailable")

// ErrBadRequest is an empty utterance, a speed outside [0.5, 2], or a voice
// the library rejected.
var ErrBadRequest = errors.New("kokoro request")

// BadRequestError is the message returned to the speech client.
type BadRequestError struct {
	Msg string
}

func (e *BadRequestError) Error() string {
	if e == nil || e.Msg == "" {
		return ErrBadRequest.Error()
	}
	return e.Msg
}

func (e *BadRequestError) Unwrap() error { return ErrBadRequest }

// SampleRate is Kokoro v1.0 playback rate.
const SampleRate = 24000

// DefaultVoice is used when the request and config omit a voice.
const DefaultVoice = "af_heart"

// Server is one python3 -m runtime.tts.kokoro_serve process.
type Server struct {
	proc         *loopbackproc.Process
	client       *http.Client
	model        string
	voices       string
	defaultVoice string
	python       string
	pyPath       string
}

var kokoroServeMarker = filepath.Join("runtime", "runtime", "tts", "kokoro_serve.py")

// Shared keeps one process for a model+voices pair.
type Shared struct {
	mu       sync.Mutex
	proc     *Server
	model    string
	voices   string
	booting  bool
	bootDone chan struct{}
}

var defaultShared = &Shared{}

// Paths resolves on-disk Kokoro files. Empty means unavailable.
func Paths(modelPath, voicesPath string) (model, voices string) {
	model = existingFile(modelPath)
	voices = existingFile(voicesPath)
	if model == "" {
		model = existingFile(envconfig.KokoroModel())
	}
	if voices == "" {
		voices = existingFile(envconfig.KokoroVoices())
	}
	if model == "" || voices == "" {
		return "", ""
	}
	return model, voices
}

func existingFile(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	st, err := os.Stat(p)
	if err != nil || st.IsDir() {
		return ""
	}
	return p
}

// Available is true when both local files are configured.
func Available(modelPath, voicesPath string) bool {
	m, v := Paths(modelPath, voicesPath)
	return m != "" && v != ""
}

// Warm starts the shared process in the background.
func Warm(modelPath, voicesPath, defaultVoice string) {
	m, v := Paths(modelPath, voicesPath)
	if m == "" {
		return
	}
	go func() {
		_, _ = defaultShared.ensure(context.Background(), m, v, defaultVoice)
	}()
}

// Speak synthesizes one utterance as a 16-bit mono WAV.
func Speak(ctx context.Context, modelPath, voicesPath, text, voice, lang, phonemes, emotion string, speed float64, defaultVoice string) (wav []byte, rate int, err error) {
	return defaultShared.Speak(ctx, modelPath, voicesPath, text, voice, lang, phonemes, emotion, speed, defaultVoice)
}

// SpeakStream synthesizes one utterance and calls emit for each PCM16 chunk.
func SpeakStream(ctx context.Context, modelPath, voicesPath, text, voice, lang, phonemes, emotion string, speed float64, defaultVoice string, emit func(rate int, pcm []byte) error) error {
	return defaultShared.SpeakStream(ctx, modelPath, voicesPath, text, voice, lang, phonemes, emotion, speed, defaultVoice, emit)
}

func (s *Shared) Speak(ctx context.Context, modelPath, voicesPath, text, voice, lang, phonemes, emotion string, speed float64, defaultVoice string) ([]byte, int, error) {
	m, v := Paths(modelPath, voicesPath)
	if m == "" {
		return nil, 0, ErrUnavailable
	}
	voice = resolveVoice(voice, defaultVoice)
	lang, err := ResolveLang(voice, lang)
	if err != nil {
		return nil, 0, err
	}
	if err := validateSpeed(speed); err != nil {
		return nil, 0, err
	}
	if _, emotion, err = ApplyEmotion(speed, emotion); err != nil {
		return nil, 0, err
	}
	s.mu.Lock() // hold across ensure+speak so a second utterance waits
	defer s.mu.Unlock()
	proc, err := s.ensureLocked(ctx, m, v, defaultVoice)
	if err != nil {
		return nil, 0, err
	}
	return proc.Speak(ctx, text, voice, lang, phonemes, emotion, speed)
}

func (s *Shared) SpeakStream(ctx context.Context, modelPath, voicesPath, text, voice, lang, phonemes, emotion string, speed float64, defaultVoice string, emit func(rate int, pcm []byte) error) error {
	m, v := Paths(modelPath, voicesPath)
	if m == "" {
		return ErrUnavailable
	}
	voice = resolveVoice(voice, defaultVoice)
	lang, err := ResolveLang(voice, lang)
	if err != nil {
		return err
	}
	if err := validateSpeed(speed); err != nil {
		return err
	}
	if _, emotion, err = ApplyEmotion(speed, emotion); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	proc, err := s.ensureLocked(ctx, m, v, defaultVoice)
	if err != nil {
		return err
	}
	return proc.SpeakStream(ctx, text, voice, lang, phonemes, emotion, speed, emit)
}

func resolveVoice(voice, defaultVoice string) string {
	if v := strings.TrimSpace(voice); v != "" {
		return v
	}
	if v := strings.TrimSpace(defaultVoice); v != "" {
		return v
	}
	return DefaultVoice
}

func validateSpeed(speed float64) error {
	if math.IsNaN(speed) || speed < 0.5 || speed > 2 {
		return &BadRequestError{Msg: "speed must be between 0.5 and 2"}
	}
	return nil
}

func (s *Shared) ensure(ctx context.Context, model, voices, defaultVoice string) (*Server, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ensureLocked(ctx, model, voices, defaultVoice)
}

func (s *Shared) ensureLocked(ctx context.Context, model, voices, defaultVoice string) (*Server, error) {
	for {
		if s.booting {
			done := s.bootDone
			s.mu.Unlock()
			if done == nil {
				s.mu.Lock()
				continue
			}
			select {
			case <-ctx.Done():
				s.mu.Lock()
				return nil, ctx.Err()
			case <-done:
			}
			s.mu.Lock()
			continue
		}
		if s.proc != nil && s.model == model && s.voices == voices {
			proc := s.proc
			err := proc.Wait(ctx)
			if proc.Ready() {
				if err != nil {
					return nil, err
				}
				return proc, nil
			}
			// A cancel while the child is still loading leaves it in place.
			// A crash or a failed health check drops it so the next speak
			// can start a new process. This request starts one when ctx is live.
			if proc.Loading() && ctx.Err() != nil {
				if err != nil {
					return nil, err
				}
				return nil, ctx.Err()
			}
			s.proc = nil
			s.model = ""
			s.voices = ""
			s.mu.Unlock()
			proc.Close()
			s.mu.Lock()
			if ctx.Err() != nil {
				if err != nil {
					return nil, err
				}
				return nil, ctx.Err()
			}
			continue
		}
		old := s.proc
		s.proc = nil
		s.model = ""
		s.voices = ""
		s.booting = true
		done := make(chan struct{})
		s.bootDone = done
		s.mu.Unlock()

		if old != nil {
			old.Close()
		}
		proc, err := StartServer(ctx, model, voices, defaultVoice)
		if err == nil {
			err = proc.Wait(ctx)
		}
		s.mu.Lock()
		if err != nil {
			if proc != nil {
				if (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) && proc.Loading() {
					s.proc = proc
					s.model = model
					s.voices = voices
					s.booting = false
					close(done)
					s.bootDone = nil
					return nil, err
				}
				proc.Close()
			}
			s.booting = false
			close(done)
			s.bootDone = nil
			return nil, err
		}
		s.proc = proc
		s.model = model
		s.voices = voices
		s.booting = false
		close(done)
		s.bootDone = nil
		return proc, nil
	}
}

// StartServer launches the serve module on a free loopback port.
func StartServer(ctx context.Context, modelPath, voicesPath, defaultVoice string) (*Server, error) {
	_ = ctx
	modelPath = strings.TrimSpace(modelPath)
	voicesPath = strings.TrimSpace(voicesPath)
	if modelPath == "" || voicesPath == "" {
		return nil, fmt.Errorf("%w: model or voices empty", ErrUnavailable)
	}
	if st, err := os.Stat(modelPath); err != nil || st.IsDir() {
		return nil, fmt.Errorf("%w: model missing", ErrUnavailable)
	}
	if st, err := os.Stat(voicesPath); err != nil || st.IsDir() {
		return nil, fmt.Errorf("%w: voices missing", ErrUnavailable)
	}
	python, err := lookPython()
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	pyPath := runtimePythonPath()
	if pyPath == "" {
		return nil, fmt.Errorf("%w: runtime package not found (set ZEROLLAMA_REPO)", ErrUnavailable)
	}
	dv := strings.TrimSpace(defaultVoice)
	if dv == "" {
		dv = DefaultVoice
	}
	s := &Server{
		proc: loopbackproc.New(loopbackproc.Config{
			Name:           "kokoro",
			HealthTimeout:  envconfig.ModalityKokoroTimeout(),
			DetachStartCtx: true,
			IdleTTL:        envconfig.ModalityIdleTTL(),
		}),
		client:       &http.Client{}, // request context bounds speak
		model:        modelPath,
		voices:       voicesPath,
		defaultVoice: dv,
		python:       python,
		pyPath:       pyPath,
	}
	if err := s.spawn(); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	loopbackproc.DefaultRegistry.Register(s.proc)
	return s, nil
}

func lookPython() (string, error) {
	return loopbackproc.LookRuntimePython(kokoroServeMarker)
}

func runtimePythonPath() string {
	return loopbackproc.RuntimePythonPath(kokoroServeMarker)
}

func (s *Server) spawn() error {
	return s.proc.Start(context.Background(), func(port int) (*exec.Cmd, error) {
		cmd := exec.Command(s.python, "-m", "runtime.tts.kokoro_serve",
			"--model", s.model,
			"--voices", s.voices,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(port),
			"--default-voice", s.defaultVoice,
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

// Loading is true while the child is still starting.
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

// CloseShared stops the shared process. Tests use it so the next speak starts clean.
func CloseShared() {
	defaultShared.mu.Lock()
	proc := defaultShared.proc
	defaultShared.proc = nil
	defaultShared.model = ""
	defaultShared.voices = ""
	defaultShared.mu.Unlock()
	if proc != nil {
		proc.Close()
	}
}

// Speak posts one full WAV utterance.
func (s *Server) Speak(ctx context.Context, text, voice, lang, phonemes, emotion string, speed float64) ([]byte, int, error) {
	voice = resolveVoice(voice, s.defaultVoice)
	lang, err := ResolveLang(voice, lang)
	if err != nil {
		return nil, 0, err
	}
	if err := validateSpeed(speed); err != nil {
		return nil, 0, err
	}
	if _, emotion, err = ApplyEmotion(speed, emotion); err != nil {
		return nil, 0, err
	}
	if err := s.Wait(ctx); err != nil {
		return nil, 0, err
	}
	base, alive, _ := s.proc.Snapshot()
	client := s.client
	if !alive {
		return nil, 0, errors.New("kokoro is not running")
	}
	s.proc.Touch()
	defer s.proc.Touch()
	payload, _ := json.Marshal(speakPayload(text, voice, lang, phonemes, emotion, speed, false))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/speak", bytes.NewReader(payload))
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer res.Body.Close()
	body, err := io.ReadAll(io.LimitReader(res.Body, 32<<20))
	if err != nil {
		return nil, 0, err
	}
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return nil, 0, httpStatusError(res.StatusCode, body)
	}
	var parsed struct {
		Rate  int    `json:"rate"`
		Wav   string `json:"wav"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, 0, err
	}
	if parsed.Error != "" {
		return nil, 0, fmt.Errorf("kokoro: %s", parsed.Error)
	}
	raw, err := base64.StdEncoding.DecodeString(parsed.Wav)
	if err != nil {
		return nil, 0, err
	}
	rate := parsed.Rate
	if rate <= 0 {
		rate = SampleRate
	}
	return raw, rate, nil
}

// SpeakStream reads NDJSON PCM chunks from the loopback process.
func (s *Server) SpeakStream(ctx context.Context, text, voice, lang, phonemes, emotion string, speed float64, emit func(rate int, pcm []byte) error) error {
	if emit == nil {
		return errors.New("emit required")
	}
	voice = resolveVoice(voice, s.defaultVoice)
	lang, err := ResolveLang(voice, lang)
	if err != nil {
		return err
	}
	if err := validateSpeed(speed); err != nil {
		return err
	}
	if _, emotion, err = ApplyEmotion(speed, emotion); err != nil {
		return err
	}
	if err := s.Wait(ctx); err != nil {
		return err
	}
	base, alive, _ := s.proc.Snapshot()
	client := s.client
	if !alive {
		return errors.New("kokoro is not running")
	}
	s.proc.Touch()
	defer s.proc.Touch()
	payload, _ := json.Marshal(speakPayload(text, voice, lang, phonemes, emotion, speed, true))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/speak", bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
		return httpStatusError(res.StatusCode, body)
	}
	sc := bufio.NewScanner(res.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 8<<20)
	emitted := false
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var parsed struct {
			Rate  int    `json:"rate"`
			PCM   string `json:"pcm"`
			Done  bool   `json:"done"`
			Error string `json:"error"`
		}
		if err := json.Unmarshal(line, &parsed); err != nil {
			return err
		}
		if parsed.Error != "" {
			if !emitted {
				return &BadRequestError{Msg: parsed.Error}
			}
			return fmt.Errorf("kokoro: %s", parsed.Error)
		}
		if parsed.Done {
			return nil
		}
		if parsed.PCM == "" {
			continue
		}
		pcm, err := base64.StdEncoding.DecodeString(parsed.PCM)
		if err != nil {
			return err
		}
		rate := parsed.Rate
		if rate <= 0 {
			rate = SampleRate
		}
		if err := emit(rate, pcm); err != nil {
			return err
		}
		emitted = true
	}
	if err := sc.Err(); err != nil {
		return err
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

func speakPayload(text, voice, lang, phonemes, emotion string, speed float64, stream bool) map[string]any {
	body := map[string]any{
		"text":   text,
		"voice":  voice,
		"lang":   lang,
		"speed":  speed,
		"stream": stream,
	}
	if emotion != "" {
		body["emotion"] = emotion
	}
	if phonemes != "" {
		body["phoneme_silence"] = json.RawMessage(phonemes)
	}
	return body
}

func httpStatusError(status int, body []byte) error {
	msg := strings.TrimSpace(string(body))
	var parsed struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(body, &parsed) == nil && strings.TrimSpace(parsed.Error) != "" {
		msg = strings.TrimSpace(parsed.Error)
	}
	if status == http.StatusBadRequest {
		return &BadRequestError{Msg: msg}
	}
	return fmt.Errorf("kokoro HTTP %d: %s", status, msg)
}

func (s *Server) stderr() string {
	return s.proc.Stderr()
}
