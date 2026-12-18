package qwen4

import (
	"fmt"
	"math"
	"runtime"

	"aqlm-inference/cuda"
)

// attnBackend is implemented by backends that run the full-attention softmax on their device.
type attnBackend interface {
	// Attend is attendBatch: query j of qs sees the first nPos0+j+1 rows of keys and vals (the
	// host cache, which already holds the queries' own rows) and writes outs[j]. It returns false,
	// doing nothing, when it does not run this call.
	Attend(s *State, il int, qs [][]float32, keys, vals []float32, nPos0 int, outs [][]float32) bool
}

// AttnGPUMin is the context length from which full attention runs on the GPU; shorter contexts
// stay on the CPU (which matches the CPU reference bit for bit). Since the decode is chained the
// GPU is faster at every length (+3% decoding 32 tokens, +9% over 256), so it is 0 by default.
var AttnGPUMin = 0

const attnStageBytes = 8 << 20

type gpuAttn struct {
	fn        *cuda.Function
	q, o, sc  *cuda.Buffer
	hin, hout *cuda.HostBuffer
}

// gpuKVState mirrors a State's full-attention cache on the device, per layer: rows 0..n[il] of
// k[il] and v[il] equal the host cache's. The host cache stays the reference: Attend uploads the
// rows the device lacks and drops the ones the host no longer has (Keep after a Verify).
type gpuKVState struct {
	k, v   []*cuda.Buffer
	n, cap []int
}

func (g *GPUBackend) enableAttn(m *Model) error {
	if m.Config.HeadDim != cuda.AttnHeadDim {
		return nil
	}
	mod, err := g.Dev.LoadPTX(cuda.AttnPTX)
	if err != nil {
		return err
	}
	a := &gpuAttn{}
	if a.fn, err = mod.Function("attn_gqa"); err != nil {
		return err
	}
	if a.hin, err = g.Dev.AllocHost(attnStageBytes); err != nil {
		return err
	}
	c := m.Config
	if a.hout, err = g.Dev.AllocHost(4 * MaxBatch * c.NHead * c.HeadDim); err != nil {
		return err
	}
	g.att = a
	return nil
}

// truncKV records that layer il of s's cache now has only rows rows: the device copy must not
// keep rows past that, since the host will refill them with other tokens. Call it wherever the
// host cache is cut.
func (s *State) truncKV(il, rows int) {
	if kv := s.gpuKV; kv != nil {
		kv.n[il] = min(kv.n[il], rows)
	}
}

func freeKVState(dev *cuda.Device, kv *gpuKVState) {
	for _, l := range [][]*cuda.Buffer{kv.k, kv.v} {
		for _, b := range l {
			if b != nil {
				dev.Free(b)
			}
		}
	}
}

// grow makes *b hold at least n bytes, keeping its first keep bytes.
func (g *GPUBackend) grow(b **cuda.Buffer, n, keep int) error {
	if *b != nil && (*b).Size >= n {
		return nil
	}
	nb, err := g.alloc(n)
	if err != nil {
		return err
	}
	if *b != nil {
		if keep > 0 {
			src := *b
			if err := g.Dev.Run(func() error {
				if err := cuda.CopyDtoDLocked(nb, 0, src, 0, keep); err != nil {
					return err
				}
				return cuda.SyncLocked()
			}); err != nil {
				return err
			}
		}
		g.Dev.Free(*b)
	}
	*b = nb
	return nil
}

func (g *GPUBackend) Attend(s *State, il int, qs [][]float32, keys, vals []float32, nPos0 int, outs [][]float32) bool {
	a := g.att
	if a == nil || g.model == nil {
		return false
	}
	c := g.model.Config
	nq := len(qs)
	D := c.HeadDim
	kvs := c.NHeadKV * D
	rows := len(keys) / kvs
	if nPos0+nq < AttnGPUMin || rows != nPos0+nq || nq > MaxBatch || 4*nq*c.NHead*2*D > attnStageBytes/2 {
		return false
	}
	qstr, ostr := c.NHead*2*D, c.NHead*D
	g.mu.Lock()
	defer g.mu.Unlock()

	kv := s.gpuKV
	if kv == nil {
		kv = &gpuKVState{k: make([]*cuda.Buffer, c.NLayer), v: make([]*cuda.Buffer, c.NLayer),
			n: make([]int, c.NLayer), cap: make([]int, c.NLayer)}
		s.gpuKV = kv
		dev := g.Dev
		runtime.AddCleanup(s, func(kv *gpuKVState) { freeKVState(dev, kv) }, kv)
	}
	kv.n[il] = min(kv.n[il], rows)
	if kv.cap[il] < rows {
		capRows := max(2*kv.cap[il], rows, 1024)
		for _, b := range []**cuda.Buffer{&kv.k[il], &kv.v[il]} {
			if err := g.grow(b, 4*capRows*kvs, 4*kv.n[il]*kvs); err != nil {
				panic(fmt.Sprintf("qwen4: GPU kv cache: %v", err))
			}
		}
		kv.cap[il] = capRows
	}
	maxn := rows
	for _, p := range []struct {
		b **cuda.Buffer
		n int
	}{{&a.q, 4 * nq * qstr}, {&a.o, 4 * nq * ostr}, {&a.sc, 4 * nq * c.NHead * maxn}} {
		if err := g.grow(p.b, p.n, 0); err != nil {
			panic(fmt.Sprintf("qwen4: GPU attention scratch: %v", err))
		}
	}

	in := a.hin.F32()
	for j, q := range qs {
		copy(in[j*qstr:(j+1)*qstr], q[:qstr])
	}
	g.Dev.Label = "attn"
	err := g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(a.q, 0, a.hin, 0, 4*nq*qstr)
		// the cache rows the device lacks, through the rest of the staging buffer
		base := nq * qstr
		chunk := (len(in) - base) / (2 * kvs)
		for r := kv.n[il]; r < rows && err == nil; {
			cnt := min(rows-r, chunk)
			copy(in[base:], keys[r*kvs:(r+cnt)*kvs])
			copy(in[base+cnt*kvs:], vals[r*kvs:(r+cnt)*kvs])
			err = cuda.CopyHtoDLocked(kv.k[il], 4*r*kvs, a.hin, 4*base, 4*cnt*kvs)
			if err == nil {
				err = cuda.CopyHtoDLocked(kv.v[il], 4*r*kvs, a.hin, 4*(base+cnt*kvs), 4*cnt*kvs)
			}
			if err == nil {
				err = cuda.SyncLocked() // before the staging buffer is reused
			}
			r += cnt
		}
		if err == nil {
			scale := float32(1 / math.Sqrt(float64(D)))
			err = a.fn.LaunchLocked([3]uint32{uint32(c.NHead), uint32(nq), 1}, [3]uint32{256, 1, 1}, 0,
				a.q.Ptr, kv.k[il].Ptr, kv.v[il].Ptr, a.o.Ptr, a.sc.Ptr, uint32(nPos0), uint32(kvs),
				uint32(c.NHead/c.NHeadKV), uint32(qstr), uint32(ostr), uint32(maxn), scale)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(a.hout, 0, a.o, 0, 4*nq*ostr)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU attention: %v", err))
	}
	kv.n[il] = rows
	out := a.hout.F32()
	for j := range outs {
		copy(outs[j][:ostr], out[j*ostr:(j+1)*ostr])
	}
	return true
}
