package qwen4

import (
	"fmt"
	"time"

	"aqlm-inference/cuda"
)

// Cross-layer expert prefetch. While layer l's FFN runs, layer l+1's router is applied to layer
// l's mixed FFN input. That predicts layer l+1's experts (recall@16 80%, and 71% of the cache
// misses: TestPrefetchAccuracy). The predicted experts that are not on the GPU get cache slots
// at once. A goroutine stages their bytes in pinned memory and queues the uploads on a second
// stream, so they overlap layer l's experts and layer l+1's attention. Layer l+1's MoE waits for
// them before it reads its cache. A wrong guess costs bus time and evicts a cold expert. It never
// changes the output: the cache only decides where an expert runs.

// PrefetchK is how many of the next layer's top-ranked experts to make resident ahead of time
// (0: off).
var PrefetchK = 0

// prefetchMax caps the uploads per layer (the size of each staging buffer, in experts).
const prefetchMax = 8

type prefetcher interface {
	// PrefetchNext makes the next MoE call also rank next's experts on its input and start
	// bringing the likely ones onto the device (nil: no prefetch).
	PrefetchNext(next *layerWeights)
}

type gpuPrefetch struct {
	stream cuda.Stream
	stage  [2]*cuda.HostBuffer
	keep   []int16
	next   *layerWeights    // the layer the next MoE call prefetches for
	parity int              // alternates the staging buffers
	rDev   *cuda.Buffer     // the next layer's router logits, on the device
	rHost  *cuda.HostBuffer // and copied back
	// statistics: experts uploaded ahead of time, and how many of them a token then selected
	Issued, Used int
	// time the decode thread spent: predicting and assigning slots, and waiting for uploads
	Issue, Wait time.Duration
}

// prefetchPending is one layer's prefetch in flight: done receives the result of queueing its
// uploads, and mark[e] is set for the experts it brought in until the layer's next MoE.
type prefetchPending struct {
	done chan error
	mark []bool
}

func (g *GPUBackend) enablePrefetch(maxPer int) error {
	if g.pf != nil {
		return nil
	}
	ne := g.model.Config.NExpert
	pf := &gpuPrefetch{keep: make([]int16, ne)}
	var err error
	if pf.rDev, err = g.Dev.Alloc(4 * ne); err != nil {
		return err
	}
	if pf.rHost, err = g.Dev.AllocHost(4 * ne); err != nil {
		return err
	}
	if pf.stream, err = g.Dev.NewStream(); err != nil {
		return err
	}
	for i := range pf.stage {
		if pf.stage[i], err = g.Dev.AllocHost(prefetchMax * maxPer); err != nil {
			return err
		}
	}
	g.pf = pf
	return nil
}

// PrefetchNext implements prefetcher.
func (g *GPUBackend) PrefetchNext(next *layerWeights) {
	if g.pf != nil {
		g.pf.next = next
	}
}

// prefetchRouter returns the device router of the layer the current MoE call should prefetch
// for, or nil, and clears the request. Hold g.mu.
func (g *GPUBackend) prefetchRouter() *gpuMat {
	pf := g.pf
	if pf == nil || pf.next == nil {
		return nil
	}
	next := pf.next
	pf.next = nil
	if PrefetchK <= 0 || !UploadMisses || g.iq[next] == nil {
		return nil
	}
	if gm := g.mats[next.gateInp]; gm != nil && gm.f32 != nil {
		pf.next = next // kept for issuePrefetch
		return gm
	}
	return nil
}

// launchRouterLocked queues next's router on the input already in xbuf. Inside Dev.Run.
func (g *GPUBackend) launchRouterLocked(gm *gpuMat, m *Mat) error {
	pf := g.pf
	grid, blk := [3]uint32{uint32((m.Rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
	if err := g.fnF32.LaunchLocked(grid, blk, 0, gm.f32.Ptr, g.xbuf.Ptr, pf.rDev.Ptr, m.Rows, m.Cols); err != nil {
		return err
	}
	return cuda.CopyDtoHLocked(pf.rHost, 0, pf.rDev, 0, 4*m.Rows)
}

// issuePrefetch gives cache slots to the top PrefetchK experts of the router logits in rHost
// that are not on the device, and starts their upload. Hold g.mu, after the router's sync.
func (g *GPUBackend) issuePrefetch() {
	pf := g.pf
	next := pf.next
	pf.next = nil
	t0 := time.Now()
	defer func() { pf.Issue += time.Since(t0) }()
	ge := g.iq[next]
	pred := topK(pf.rHost.F32()[:len(ge.slotOf)], PrefetchK) // softmax keeps the order
	pf.parity++
	parity := pf.parity
	g.waitPrefetch(ge) // a prefetch the previous token left unused
	clear(pf.keep)
	for _, e := range pred {
		pf.keep[e] = 1
	}
	type upload struct{ e, sl int }
	var todo [prefetchMax]upload
	n := 0
	for _, e := range pred {
		if n == prefetchMax {
			break
		}
		if ge.slotOf[e] >= 0 {
			continue
		}
		sl := ge.stats.victimKeep2(ge.expOf, pf.keep)
		if sl < 0 {
			break
		}
		if old := ge.expOf[sl]; old >= 0 {
			ge.slotOf[old] = -1
		}
		ge.slotOf[e] = int16(sl)
		ge.expOf[sl] = int16(e)
		todo[n] = upload{e, sl}
		n++
	}
	if n == 0 {
		return
	}
	p := &prefetchPending{done: make(chan error, 1), mark: make([]bool, len(ge.slotOf))}
	for _, u := range todo[:n] {
		p.mark[u.e] = true
	}
	ge.pending = p
	pf.Issued += n

	stg := pf.stage[parity&1]
	go func() {
		stage := stg.Bytes()
		type cp struct {
			buf     *cuda.Buffer
			dst     int
			off, sz int
		}
		var cps [3 * prefetchMax]cp
		off := 0
		k := 0
		add := func(buf *cuda.Buffer, x *Experts, str uint64, e, sl int) {
			src := x.Data[e*x.perExpt : (e+1)*x.perExpt]
			copy(stage[off:], src)
			cps[k] = cp{buf, sl * int(str), off, len(src)}
			k++
			off += len(src)
		}
		for _, u := range todo[:n] {
			add(ge.gate, next.gateExps, ge.gs, u.e, u.sl)
			add(ge.up, next.upExps, ge.us, u.e, u.sl)
			add(ge.down, next.downExps, ge.ds, u.e, u.sl)
		}
		p.done <- g.Dev.Run(func() error {
			for _, c := range cps[:k] {
				if err := cuda.CopyHtoDStreamLocked(c.buf, c.dst, stg, c.off, c.sz, pf.stream); err != nil {
					return err
				}
			}
			return nil
		})
	}()
}

// waitPrefetch makes sure ge's prefetched experts are on the device before its cache is read or
// changed, and counts the ones sel uses. Hold g.mu.
func (g *GPUBackend) waitPrefetch(ge *gpuExperts, sels ...[]int) {
	p := ge.pending
	if p == nil {
		return
	}
	ge.pending = nil
	t0 := time.Now()
	defer func() { g.pf.Wait += time.Since(t0) }()
	err := <-p.done
	if err == nil {
		err = g.Dev.Run(func() error { return cuda.SyncStreamLocked(g.pf.stream) })
	}
	if err != nil {
		panic(fmt.Sprintf("qwen4: expert prefetch: %v", err))
	}
	for _, sel := range sels {
		for _, e := range sel {
			if p.mark[e] {
				g.pf.Used++
				p.mark[e] = false
			}
		}
	}
}

// drainPrefetch waits for every prefetch in flight (before the caches are reallocated). Hold g.mu.
func (g *GPUBackend) drainPrefetch() {
	for _, ge := range g.iq {
		g.waitPrefetch(ge)
	}
}
