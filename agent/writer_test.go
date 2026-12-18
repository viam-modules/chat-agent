package agent

import (
	"context"
	"sync"
	"testing"
)

// A send racing close (a background title checkpoint finishing as the
// session unloads) is dropped instead of panicking on a closed channel.
func TestWriterSendAfterClose(t *testing.T) {
	w := newWriter(t.Logf)
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			w.do(func(context.Context) error { return nil })
		}()
	}
	w.close()
	wg.Wait()
	w.do(func(context.Context) error { return nil })
	if err := w.flush(context.Background()); err != nil {
		t.Fatal(err)
	}
	w.close()
}
