package agent

import (
	"context"
	"sync"
	"time"
)

// writer applies persistence operations in order on a background goroutine
// so the agent loop never waits on MongoDB. Flush waits for everything
// queued so far.
type writer struct {
	ch   chan func(context.Context) error
	logf func(string, ...any)

	mu      sync.Mutex
	lastErr error
	done    chan struct{}

	// sendMu guards sends on ch against close: a late sender (the
	// auto-title goroutine finishing after the session closed) must not
	// send on a closed channel.
	sendMu sync.RWMutex
	closed bool
}

func newWriter(logf func(string, ...any)) *writer {
	w := &writer{ch: make(chan func(context.Context) error, 1024), logf: logf, done: make(chan struct{})}
	go w.loop()
	return w
}

func (w *writer) loop() {
	defer close(w.done)
	for fn := range w.ch {
		var err error
		for attempt := 0; attempt < 5; attempt++ {
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			err = fn(ctx)
			cancel()
			if err == nil {
				break
			}
			time.Sleep(time.Duration(attempt+1) * 200 * time.Millisecond)
		}
		if err != nil {
			w.logf("agent: persist failed: %v", err)
			w.mu.Lock()
			w.lastErr = err
			w.mu.Unlock()
		}
	}
}

func (w *writer) do(fn func(context.Context) error) {
	w.sendMu.RLock()
	defer w.sendMu.RUnlock()
	if w.closed {
		w.logf("agent: persist after close dropped")
		return
	}
	w.ch <- fn
}

// flush blocks until all queued operations ran, returning the last error.
func (w *writer) flush(ctx context.Context) error {
	ch := make(chan struct{})
	w.sendMu.RLock()
	if w.closed {
		w.sendMu.RUnlock()
		return nil // close already drained everything
	}
	select {
	case w.ch <- func(context.Context) error { close(ch); return nil }:
		w.sendMu.RUnlock()
	case <-ctx.Done():
		w.sendMu.RUnlock()
		return ctx.Err()
	}
	select {
	case <-ch:
	case <-ctx.Done():
		return ctx.Err()
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	err := w.lastErr
	w.lastErr = nil
	return err
}

func (w *writer) close() {
	w.sendMu.Lock()
	if w.closed {
		w.sendMu.Unlock()
		<-w.done
		return
	}
	w.closed = true
	close(w.ch)
	w.sendMu.Unlock()
	<-w.done
}
