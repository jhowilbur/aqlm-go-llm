// Package par runs data-parallel loops on a pool of long-lived worker goroutines.
//
// Spawning goroutines and waiting on a sync.WaitGroup for every matrix product costs about
// 1-2 µs per call (measured on a Ryzen 5 7500F, Go 1.26), which adds up when a forward pass
// makes hundreds of small calls. Here the workers stay alive, wait for work by spinning on
// an atomic generation for a short while (then park on a channel so an idle program uses no
// CPU), claim chunks of the loop with an atomic counter, and the caller works too. The same
// empty dispatch measured about 0.2-0.3 µs.
package par

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// spinIters is how many times an idle worker polls for new work before it parks.
// About 20-50 µs on current CPUs: long enough to stay hot between the operations of
// one forward pass, short enough not to burn a core when the program is idle.
const spinIters = 1 << 14

type job struct {
	fn      func(lo, hi int)
	n, step int
	next    atomic.Int64
	_       [56]byte // keep the claim counter and the done counter on separate cache lines
	pending atomic.Int64
}

type worker struct {
	wake     chan struct{}
	sleeping atomic.Int32
	_        [56]byte
}

// Pool is a set of persistent workers. The zero value is not usable; use New or Default.
type Pool struct {
	workers []*worker
	cur     atomic.Pointer[job]
	mu      sync.Mutex // one parallel loop at a time; nested or concurrent calls run inline
	busy    atomic.Bool
}

// New starts a pool that runs loops on n goroutines in total (the caller counts as one).
func New(n int) *Pool {
	if n < 1 {
		n = 1
	}
	p := &Pool{}
	for i := 0; i < n-1; i++ {
		w := &worker{wake: make(chan struct{}, 1)}
		p.workers = append(p.workers, w)
		go p.loop(w)
	}
	return p
}

var (
	defOnce sync.Once
	def     *Pool
)

// Default returns a process-wide pool with GOMAXPROCS workers.
func Default() *Pool {
	defOnce.Do(func() { def = New(runtime.GOMAXPROCS(0)) })
	return def
}

// Size reports how many goroutines (caller included) run a loop.
func (p *Pool) Size() int { return len(p.workers) + 1 }

// For calls fn(lo, hi) on disjoint ranges that cover [0, n), each at most grain long,
// spread over the pool, and returns when all are done. A loop that is already running
// on this pool (a nested call, or a call from another goroutine) runs inline instead.
func (p *Pool) For(n, grain int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	if grain < 1 {
		grain = 1
	}
	if n <= grain || len(p.workers) == 0 || !p.busy.CompareAndSwap(false, true) {
		fn(0, n)
		return
	}
	j := &job{fn: fn, n: n, step: grain}
	chunks := (n + grain - 1) / grain
	j.pending.Store(int64(chunks))
	p.cur.Store(j)
	for _, w := range p.workers {
		if w.sleeping.Load() == 1 && w.sleeping.CompareAndSwap(1, 0) {
			w.wake <- struct{}{}
		}
	}
	run(j)
	for j.pending.Load() > 0 {
		// The remaining chunks are running on other workers; they are short.
	}
	p.busy.Store(false)
}

// run claims and runs chunks of j until none are left.
func run(j *job) {
	for {
		c := j.next.Add(1) - 1
		lo := int(c) * j.step
		if lo >= j.n {
			return
		}
		hi := lo + j.step
		if hi > j.n {
			hi = j.n
		}
		j.fn(lo, hi)
		j.pending.Add(-1)
	}
}

func (p *Pool) loop(w *worker) {
	var seen *job
	for {
		j := p.cur.Load()
		if j == seen {
			// Wait for the next job: spin first, then park.
			for i := 0; i < spinIters && j == seen; i++ {
				if i&255 == 255 {
					runtime.Gosched()
				}
				j = p.cur.Load()
			}
			if j == seen {
				w.sleeping.Store(1)
				if j = p.cur.Load(); j != seen {
					if !w.sleeping.CompareAndSwap(1, 0) {
						<-w.wake // the caller already sent a token for this job; drain it
					}
				} else {
					<-w.wake
					j = p.cur.Load()
				}
			}
		}
		seen = j
		if j != nil {
			run(j)
		}
	}
}
