package loopbackproc

import (
	"context"
	"net/http"
	"sync"
	"testing"
	"time"
)

func TestRegistryNilAndZeroValue(t *testing.T) {
	var nilReg *Registry
	p := New(Config{Name: "nil-test"})
	nilReg.Register(p)
	nilReg.Unregister(p)
	if snaps := nilReg.Snapshots(); snaps != nil {
		t.Fatalf("nil registry Snapshots = %+v, want nil", snaps)
	}

	var zero Registry
	zero.Register(nil)
	zero.Unregister(nil)
	if snaps := zero.Snapshots(); len(snaps) != 0 {
		t.Fatalf("empty zero registry Snapshots = %+v, want empty", snaps)
	}
	zero.Register(p)
	zero.Register(p) // idempotent
	snaps := zero.Snapshots()
	if len(snaps) != 1 || snaps[0].Name != "nil-test" || snaps[0].State != StateStopped {
		t.Fatalf("unexpected zero registry snapshots: %+v", snaps)
	}
	zero.Unregister(p)
	zero.Unregister(p) // idempotent
	if snaps := zero.Snapshots(); len(snaps) != 0 {
		t.Fatalf("after Unregister, Snapshots = %+v, want empty", snaps)
	}
}

func TestRegistrySnapshotsSortedByNameAndBaseURL(t *testing.T) {
	reg := NewRegistry()

	pZ := New(Config{
		Name:          "whisper-server",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	pA1 := New(Config{
		Name:          "kokoro",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	pA2 := New(Config{
		Name:          "kokoro",
		HealthTimeout: 5 * time.Second,
		HealthClient:  &http.Client{Timeout: 200 * time.Millisecond},
		PollInterval:  10 * time.Millisecond,
	})
	defer pZ.Close()
	defer pA1.Close()
	defer pA2.Close()

	for _, p := range []*Process{pZ, pA1, pA2} {
		if err := p.Start(context.Background(), startPythonHealthServer(0)); err != nil {
			t.Fatalf("Start %s: %v", p.cfg.Name, err)
		}
		if err := p.Wait(context.Background()); err != nil {
			t.Fatalf("Wait %s: %v", p.cfg.Name, err)
		}
		reg.Register(p)
	}

	snaps := reg.Snapshots()
	if len(snaps) != 3 {
		t.Fatalf("len(Snapshots) = %d, want 3", len(snaps))
	}
	if snaps[0].Name != "kokoro" || snaps[1].Name != "kokoro" || snaps[2].Name != "whisper-server" {
		t.Fatalf("unexpected name order: %q, %q, %q", snaps[0].Name, snaps[1].Name, snaps[2].Name)
	}
	if snaps[0].BaseURL >= snaps[1].BaseURL {
		t.Fatalf("expected kokoro BaseURLs sorted ascending: %q vs %q", snaps[0].BaseURL, snaps[1].BaseURL)
	}
	for _, st := range snaps {
		if st.State != StateReady || st.PID <= 0 {
			t.Fatalf("expected ready snapshot with PID, got %+v", st)
		}
	}

	beforeTouch := pA1.Status().LastUsedAt
	time.Sleep(5 * time.Millisecond)
	pA1.Touch()
	afterTouch := pA1.Status().LastUsedAt
	if !afterTouch.After(beforeTouch) {
		t.Fatalf("Touch did not advance LastUsedAt: before=%v after=%v", beforeTouch, afterTouch)
	}

	reg.Unregister(pA1)
	snaps = reg.Snapshots()
	if len(snaps) != 2 {
		t.Fatalf("after Unregister, len(Snapshots) = %d, want 2", len(snaps))
	}
}

func TestRegistryConcurrentAccess(t *testing.T) {
	reg := NewRegistry()
	procs := make([]*Process, 16)
	for i := range procs {
		procs[i] = New(Config{Name: "sidecar"})
	}

	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for iter := range 100 {
				p := procs[(id+iter)%len(procs)]
				reg.Register(p)
				p.Touch()
				_ = reg.Snapshots()
				if iter%2 == 0 {
					reg.Unregister(p)
				}
			}
		}(g)
	}
	wg.Wait()

	for _, p := range procs {
		reg.Unregister(p)
	}
	if snaps := reg.Snapshots(); len(snaps) != 0 {
		t.Fatalf("expected empty registry after cleanup, got %d", len(snaps))
	}
}

func TestDefaultRegistry(t *testing.T) {
	if DefaultRegistry == nil {
		t.Fatal("DefaultRegistry is nil")
	}
	p := New(Config{Name: "default-reg-test"})
	DefaultRegistry.Register(p)
	t.Cleanup(func() {
		DefaultRegistry.Unregister(p)
	})

	found := false
	for _, st := range DefaultRegistry.Snapshots() {
		if st.Name == "default-reg-test" {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("expected registered process in DefaultRegistry.Snapshots()")
	}
}
