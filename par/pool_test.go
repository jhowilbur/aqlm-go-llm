package par

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestForCoversRangeOnce(t *testing.T) {
	p := New(6)
	for _, n := range []int{1, 2, 7, 64, 1000, 4097} {
		for _, g := range []int{1, 3, 16, 5000} {
			hits := make([]int32, n)
			p.For(n, g, func(lo, hi int) {
				if hi-lo > g {
					t.Errorf("chunk %d..%d longer than grain %d", lo, hi, g)
				}
				for i := lo; i < hi; i++ {
					atomic.AddInt32(&hits[i], 1)
				}
			})
			for i, h := range hits {
				if h != 1 {
					t.Fatalf("n=%d grain=%d: index %d visited %d times", n, g, i, h)
				}
			}
		}
	}
}

func TestNestedAndConcurrent(t *testing.T) {
	p := New(4)
	var total atomic.Int64
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := 0; r < 200; r++ {
				p.For(10, 1, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						p.For(10, 1, func(lo2, hi2 int) { total.Add(int64(hi2 - lo2)) }) // nested: runs inline
					}
				})
			}
		}()
	}
	wg.Wait()
	if got, want := total.Load(), int64(8*200*10*10); got != want {
		t.Fatalf("total %d, want %d", got, want)
	}
}

func TestParksWhenIdle(t *testing.T) {
	p := New(4)
	p.For(100, 1, func(lo, hi int) {})
	time.Sleep(50 * time.Millisecond) // workers give up spinning and park
	for i, w := range p.workers {
		if w.sleeping.Load() != 1 {
			t.Errorf("worker %d still spinning after 50 ms idle", i)
		}
	}
	var n atomic.Int64
	p.For(100, 1, func(lo, hi int) { n.Add(int64(hi - lo)) }) // and wake up again
	if n.Load() != 100 {
		t.Fatalf("after parking: %d", n.Load())
	}
}

// Dispatch cost of an empty parallel loop: the pool vs. spawning goroutines + WaitGroup.
func BenchmarkDispatchPool(b *testing.B) {
	p := New(runtime.GOMAXPROCS(0))
	var sink atomic.Int64
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p.For(p.Size(), 1, func(lo, hi int) { sink.Add(1) })
	}
}

func BenchmarkDispatchSpawn(b *testing.B) {
	n := runtime.GOMAXPROCS(0)
	var sink atomic.Int64
	for i := 0; i < b.N; i++ {
		var wg sync.WaitGroup
		for w := 0; w < n; w++ {
			wg.Add(1)
			go func() { sink.Add(1); wg.Done() }()
		}
		wg.Wait()
	}
}
