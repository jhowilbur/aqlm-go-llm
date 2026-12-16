package qwen4

import (
	"fmt"
	"runtime"
	"sort"
	"sync"

	"aqlm-inference/cuda"
	"aqlm-inference/quant"
)

// GPUBackend runs matrix-vector products for the weights it holds on an NVIDIA GPU and falls
// back to the CPU for the rest (the routed experts stay on the CPU). Weights are re-quantized
// to int8 with one float scale per 32 weights when they are uploaded.
type GPUBackend struct {
	Dev   *cuda.Device
	fn    *cuda.Function
	fnF32 *cuda.Function
	mu    sync.Mutex
	mats  map[*Mat]*gpuMat
	xbuf  *cuda.Buffer
	ybuf  *cuda.Buffer
	xh    *cuda.HostBuffer // pinned staging for inputs
	yh    *cuda.HostBuffer // pinned staging for outputs
	cpu   CPUBackend
	Bytes int64 // device bytes used by weights
	model *Model
	ssm   *gpuSSM // linear-attention layers run whole on the device
	hc    *gpuHC  // hyper-connection mixers

	// routed experts kept in their GGUF format, per layer
	iq           map[*layerWeights]*gpuExperts
	iqFn         [4]*cuda.Function
	iqTab        [4]*cuda.Buffer
	sgn          *cuda.Buffer
	siluFn       *cuda.Function
	gbuf         *cuda.Buffer // [slots][nff] gate outputs, then activations
	ubuf         *cuda.Buffer // [slots][nff] up outputs
	dbuf         *cuda.Buffer // [slots+1][NEmbd] down outputs and the shared expert
	shg          *cuda.Buffer
	shu          *cuda.Buffer
	ExpertLayers int // layers with an expert cache on the GPU
	ExpertSlots  int // cache slots per layer (of NExpert experts)
	Swaps        int // experts copied into the caches so far
	Hits, Misses int // routed-expert lookups served by the GPU caches / by the CPU
}

// MaxExpertSlots caps the expert cache slots per layer (0: as many as fit).
var MaxExpertSlots int

type gpuExperts struct {
	gate, up, down *cuda.Buffer // cache slots, each holding one expert's GGUF bytes
	gt, ut, dt     cuda.IQType
	gs, us, ds     uint64  // bytes per expert
	slotOf         []int16 // expert -> slot, or -1
	expOf          []int16 // slot -> expert, or -1
	count          []uint32
}

func iqType(t quant.Type) (cuda.IQType, bool) {
	switch t {
	case quant.IQ2_XXS:
		return cuda.IQ2XXS, true
	case quant.IQ2_XS:
		return cuda.IQ2XS, true
	case quant.IQ2_S:
		return cuda.IQ2S, true
	case quant.IQ3_XXS:
		return cuda.IQ3XXS, true
	}
	return 0, false
}

// MoE implements moeBackend. Each layer keeps a cache of its most used experts on the GPU
// (least-frequently-used replacement, one swap per call); cached experts and the shared expert
// run on the GPU while the CPU runs the rest.
func (g *GPUBackend) MoE(lw *layerWeights, sel []int, x, ys []float32, onDev []bool, cpu func(miss []int)) bool {
	ge := g.iq[lw]
	if ge == nil || len(sel) > 8 {
		return false
	}
	shG, shU, shD := g.mats[lw.gateShexp], g.mats[lw.upShexp], g.mats[lw.downShexp]
	nff, n := lw.gateExps.Rows, lw.downExps.Rows
	nsh := lw.gateShexp.Rows
	var ids0, ids1 uint32
	var hits [8]int
	var miss []int
	nh := 0
	for i, e := range sel {
		ge.count[e]++
		if sl := ge.slotOf[e]; sl >= 0 {
			if nh < 4 {
				ids0 |= uint32(sl) << (8 * nh)
			} else {
				ids1 |= uint32(sl) << (8 * (nh - 4))
			}
			hits[nh] = i
			nh++
			onDev[i] = true
		} else {
			onDev[i] = false
			miss = append(miss, e)
		}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.Hits += nh
	g.Misses += len(miss)
	blk := [3]uint32{256, 1, 1}
	cols := lw.gateExps.Cols
	copy(g.xh.F32(), x[:cols])
	var err error
	iq := func(t cuda.IQType, w *cuda.Buffer, estr uint64, xp, yp uintptr, rows, cols, xstr int) {
		if err == nil {
			err = g.iqFn[t].LaunchLocked([3]uint32{uint32((rows + 7) / 8), uint32(nh), 1}, blk, 0,
				w.Ptr, xp, yp, g.iqTab[t].Ptr, g.sgn.Ptr, uint32(rows), uint32(cols), estr, uint32(xstr), ids0, ids1)
		}
	}
	q8 := func(gm *gpuMat, m *Mat, xp, yp uintptr) {
		if err == nil {
			err = g.fn.LaunchLocked([3]uint32{uint32((m.Rows + 7) / 8), 1, 1}, blk, 0, gm.q.Ptr, gm.s.Ptr, xp, yp, m.Rows, m.Cols)
		}
	}
	silu := func(a, b uintptr, cnt int) {
		if err == nil {
			err = g.siluFn.LaunchLocked([3]uint32{uint32((cnt + 255) / 256), 1, 1}, blk, 0, a, b, uint32(cnt))
		}
	}
	// queue everything; the CPU works on the misses while the GPU runs it
	rerr := g.Dev.Run(func() error {
		err = cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*cols)
		if nh > 0 {
			iq(ge.gt, ge.gate, ge.gs, g.xbuf.Ptr, g.gbuf.Ptr, nff, cols, 0)
			iq(ge.ut, ge.up, ge.us, g.xbuf.Ptr, g.ubuf.Ptr, nff, cols, 0)
			silu(g.gbuf.Ptr, g.ubuf.Ptr, nh*nff)
			// down reads slot k's activations at gbuf[k*nff]: the kernel's input stride
			iq(ge.dt, ge.down, ge.ds, g.gbuf.Ptr, g.dbuf.Ptr, n, nff, nff)
		}
		q8(shG, lw.gateShexp, g.xbuf.Ptr, g.shg.Ptr)
		q8(shU, lw.upShexp, g.xbuf.Ptr, g.shu.Ptr)
		silu(g.shg.Ptr, g.shu.Ptr, nsh)
		q8(shD, lw.downShexp, g.shg.Ptr, g.dbuf.Ptr+uintptr(8*n*4))
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, g.dbuf, 0, 4*9*n)
		}
		return err
	})
	cpu(miss)
	if rerr == nil {
		rerr = g.Dev.Run(cuda.SyncLocked)
	}
	if rerr != nil {
		panic(fmt.Sprintf("qwen4: GPU MoE %s: %v", lw.gateExps.Name, rerr))
	}
	host := g.yh.F32()
	for k := 0; k < nh; k++ {
		i := hits[k]
		copy(ys[i*n:(i+1)*n], host[k*n:(k+1)*n])
	}
	copy(ys[len(sel)*n:(len(sel)+1)*n], host[8*n:9*n])

	// cache maintenance: bring in one missed expert if it is used more than the coldest one
	if len(miss) > 0 {
		best := miss[0]
		for _, e := range miss[1:] {
			if ge.count[e] > ge.count[best] {
				best = e
			}
		}
		victim, vc := -1, ^uint32(0)
		for sl, e := range ge.expOf {
			if e < 0 {
				victim, vc = sl, 0
				break
			}
			if c := ge.count[e]; c < vc {
				victim, vc = sl, c
			}
		}
		if victim >= 0 && (ge.expOf[victim] < 0 || ge.count[best] > vc+1) {
			g.loadExpert(lw, ge, best, victim)
		}
	}
	return true
}

// loadExpert copies expert e's gate, up and down rows into cache slot sl.
func (g *GPUBackend) loadExpert(lw *layerWeights, ge *gpuExperts, e, sl int) {
	if old := ge.expOf[sl]; old >= 0 {
		ge.slotOf[old] = -1
	}
	cp := func(buf *cuda.Buffer, x *Experts, str uint64) error {
		return cuda.Upload(g.Dev, buf, sl*int(str), x.Data[e*x.perExpt:(e+1)*x.perExpt])
	}
	if err := cp(ge.gate, lw.gateExps, ge.gs); err != nil {
		panic(err)
	}
	if err := cp(ge.up, lw.upExps, ge.us); err != nil {
		panic(err)
	}
	if err := cp(ge.down, lw.downExps, ge.ds); err != nil {
		panic(err)
	}
	ge.slotOf[e] = int16(sl)
	ge.expOf[sl] = int16(e)
	g.Swaps++
}

// enableExperts sets up the expert caches: every layer whose experts are i-quants gets the same
// number of cache slots, as many as fit while free device memory stays above reserveMiB.
func (g *GPUBackend) enableExperts(m *Model, reserveMiB int) error {
	dev := g.Dev
	mod, err := dev.LoadPTX(cuda.IQKernelsPTX)
	if err != nil {
		return err
	}
	for t := cuda.IQ2XXS; t <= cuda.IQ3XXS; t++ {
		if g.iqFn[t], err = mod.Function(cuda.IQKernelName(t)); err != nil {
			return err
		}
	}
	if g.siluFn, err = mod.Function("silu_mul"); err != nil {
		return err
	}
	for i, qt := range []quant.Type{quant.IQ2_XXS, quant.IQ2_XS, quant.IQ2_S, quant.IQ3_XXS} {
		tab := quant.GridTable(qt)
		if g.iqTab[i], err = dev.Alloc(len(tab)); err != nil {
			return err
		}
		if err = cuda.Upload(dev, g.iqTab[i], 0, tab); err != nil {
			return err
		}
	}
	if g.sgn, err = dev.Alloc(128); err != nil {
		return err
	}
	if err = cuda.Upload(dev, g.sgn, 0, quant.KSigns()); err != nil {
		return err
	}
	c := m.Config
	alloc := func(n int) *cuda.Buffer {
		if err != nil {
			return nil
		}
		var b *cuda.Buffer
		b, err = dev.Alloc(n)
		return b
	}
	g.gbuf = alloc(4 * 8 * c.NFFExp)
	g.ubuf = alloc(4 * 8 * c.NFFExp)
	g.dbuf = alloc(4 * 9 * c.NEmbd)
	g.shg = alloc(4 * c.NFFShexp)
	g.shu = alloc(4 * c.NFFShexp)
	if err != nil {
		return err
	}

	var layers []*layerWeights
	perSlot := 0
	for i := range m.w.layers {
		lw := &m.w.layers[i]
		_, ok1 := iqType(lw.gateExps.Type)
		_, ok2 := iqType(lw.upExps.Type)
		_, ok3 := iqType(lw.downExps.Type)
		if !ok1 || !ok2 || !ok3 || g.mats[lw.gateShexp] == nil || g.mats[lw.upShexp] == nil || g.mats[lw.downShexp] == nil {
			continue
		}
		layers = append(layers, lw)
		perSlot += lw.gateExps.perExpt + lw.upExps.perExpt + lw.downExps.perExpt
	}
	if len(layers) == 0 {
		return nil
	}
	free, _, err := dev.MemInfo()
	if err != nil {
		return err
	}
	avail := int64(free) - int64(reserveMiB)<<20
	slots := int(min(int64(c.NExpert), avail/int64(perSlot)))
	if MaxExpertSlots > 0 {
		slots = min(slots, MaxExpertSlots)
	}
	if slots < c.NExpertUsed {
		return nil
	}
	g.iq = map[*layerWeights]*gpuExperts{}
	for _, lw := range layers {
		gt, _ := iqType(lw.gateExps.Type)
		ut, _ := iqType(lw.upExps.Type)
		dt, _ := iqType(lw.downExps.Type)
		ge := &gpuExperts{gt: gt, ut: ut, dt: dt,
			gs: uint64(lw.gateExps.perExpt), us: uint64(lw.upExps.perExpt), ds: uint64(lw.downExps.perExpt),
			slotOf: make([]int16, c.NExpert), expOf: make([]int16, slots), count: make([]uint32, c.NExpert)}
		for i := range ge.slotOf {
			ge.slotOf[i] = -1
		}
		for i := range ge.expOf {
			ge.expOf[i] = -1
		}
		ge.gate = alloc(slots * lw.gateExps.perExpt)
		ge.up = alloc(slots * lw.upExps.perExpt)
		ge.down = alloc(slots * lw.downExps.perExpt)
		if err != nil {
			return err
		}
		g.iq[lw] = ge
		g.Bytes += int64(slots) * int64(lw.gateExps.perExpt+lw.upExps.perExpt+lw.downExps.perExpt)
	}
	g.ExpertSlots = slots
	g.ExpertLayers = len(layers)
	return nil
}

type gpuMat struct {
	q, s *cuda.Buffer // int8 weights and per-32 scales, or
	f32  *cuda.Buffer // float32 weights (the routers, kept exact)
}

// MatVec implements Backend.
func (g *GPUBackend) MatVec(m *Mat, x, out []float32) {
	gm := g.mats[m]
	if gm == nil {
		g.cpu.MatVec(m, x, out)
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	xh, yh := g.xh.F32(), g.yh.F32()
	copy(xh, x[:m.Cols])
	err := g.Dev.Run(func() error {
		if err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*m.Cols); err != nil {
			return err
		}
		grid, blk := [3]uint32{uint32((m.Rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
		var err error
		if gm.f32 != nil {
			err = g.fnF32.LaunchLocked(grid, blk, 0, gm.f32.Ptr, g.xbuf.Ptr, g.ybuf.Ptr, m.Rows, m.Cols)
		} else {
			err = g.fn.LaunchLocked(grid, blk, 0, gm.q.Ptr, gm.s.Ptr, g.xbuf.Ptr, g.ybuf.Ptr, m.Rows, m.Cols)
		}
		if err != nil {
			return err
		}
		if err := cuda.CopyDtoHLocked(g.yh, 0, g.ybuf, 0, 4*m.Rows); err != nil {
			return err
		}
		return cuda.SyncLocked()
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU matvec %s: %v", m.Name, err))
	}
	copy(out[:m.Rows], yh)
}

// denseMats lists the matrices every token uses, except the routed experts.
func (w *weights) denseMats() []*Mat {
	var ms []*Mat
	add := func(m ...*Mat) {
		for _, x := range m {
			if x != nil {
				ms = append(ms, x)
			}
		}
	}
	add(w.output, w.hcHeadDown, w.hcHeadUp)
	for i := range w.layers {
		l := &w.layers[i]
		add(l.hcAttnDownInject, l.hcAttnUp, l.hcFFNDownInject, l.hcFFNUp,
			l.wq, l.wk, l.wv, l.wo, l.wqkvz, l.wBetaAlph, l.ssmOut,
			l.pleKey, l.pleValue, l.gateShexp, l.upShexp, l.downShexp)
	}
	return ms
}

// EnableGPU uploads the dense weights to GPU 0, up to budgetMiB MiB, and switches the model to
// the GPU backend. Matrices that do not fit keep running on the CPU.
func EnableGPU(m *Model, budgetMiB int) (*GPUBackend, error) {
	dev, err := cuda.Open(0)
	if err != nil {
		return nil, err
	}
	mod, err := dev.LoadPTX(cuda.MatVecQ8PTX)
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("matvec_q8")
	if err != nil {
		return nil, err
	}
	g := &GPUBackend{Dev: dev, fn: fn, mats: map[*Mat]*gpuMat{}}

	mats := m.w.denseMats()
	maxCols, maxRows := 0, 0
	for _, x := range mats {
		maxCols = max(maxCols, x.Cols)
		maxRows = max(maxRows, x.Rows)
	}
	if g.xbuf, err = dev.Alloc(maxCols * 4); err != nil {
		return nil, err
	}
	if g.ybuf, err = dev.Alloc(maxRows * 4); err != nil {
		return nil, err
	}
	if g.xh, err = dev.AllocHost(maxCols * 4); err != nil {
		return nil, err
	}
	if g.yh, err = dev.AllocHost(max(maxRows, 9*m.Config.NEmbd) * 4); err != nil {
		return nil, err
	}

	// the CPU is slowest on the 5- and 6-bit k-quants, so those go first if memory runs short
	cost := func(t quant.Type) int {
		switch t {
		case quant.Q5_K, quant.Q6_K:
			return 0
		case quant.Q4_K:
			return 1
		case quant.BF16, quant.F16, quant.F32:
			return 2
		}
		return 3
	}
	sort.SliceStable(mats, func(i, j int) bool { return cost(mats[i].Type) < cost(mats[j].Type) })

	budget := int64(budgetMiB) << 20
	for _, x := range mats {
		if x.Cols%cuda.Q8Block != 0 {
			continue
		}
		need := int64(x.Rows*x.Cols) + int64(x.Rows*x.Cols/cuda.Q8Block*4)
		if g.Bytes+need > budget {
			continue
		}
		gm, err := uploadQ8(dev, x)
		if err != nil {
			return nil, fmt.Errorf("upload %s: %w", x.Name, err)
		}
		g.mats[x] = gm
		g.Bytes += need
	}
	// the routers stay float32 (expert selection must match the reference exactly)
	modF, err := dev.LoadPTX(cuda.MatVecF32PTX)
	if err != nil {
		return nil, err
	}
	if g.fnF32, err = modF.Function("matvec_f32"); err != nil {
		return nil, err
	}
	for i := range m.w.layers {
		r := m.w.layers[i].gateInp
		if r == nil || r.Type != quant.F32 || r.Cols%4 != 0 {
			continue
		}
		b, err := dev.Alloc(len(r.Data))
		if err != nil {
			return nil, err
		}
		if err := cuda.Upload(dev, b, 0, r.Data); err != nil {
			return nil, err
		}
		g.mats[r] = &gpuMat{f32: b}
		g.Bytes += int64(len(r.Data))
	}

	g.model = m
	if err := g.enableHC(m); err != nil {
		return nil, fmt.Errorf("hc mixer: %w", err)
	}
	if err := g.enableSSM(m); err != nil {
		return nil, fmt.Errorf("linear attention: %w", err)
	}
	if err := g.enableExperts(m, 400); err != nil {
		return nil, fmt.Errorf("experts: %w", err)
	}
	m.Backend = g
	return g, nil
}

// Coverage reports how many of the dense matrices are on the GPU.
func (g *GPUBackend) Coverage(m *Model) (onGPU, total int) {
	for _, x := range m.w.denseMats() {
		total++
		if g.mats[x] != nil {
			onGPU++
		}
	}
	return
}

// uploadQ8 dequantizes x on the CPU (in parallel, a slab of rows at a time), re-quantizes it to
// int8 + per-32 scales and copies it to the device.
func uploadQ8(dev *cuda.Device, x *Mat) (*gpuMat, error) {
	nb := x.Cols / cuda.Q8Block
	qb, err := dev.Alloc(x.Rows * x.Cols)
	if err != nil {
		return nil, err
	}
	sb, err := dev.Alloc(x.Rows * nb * 4)
	if err != nil {
		dev.Free(qb)
		return nil, err
	}
	slab := max(1, (16<<20)/x.Cols) // about 16M weights per slab
	q := make([]int8, slab*x.Cols)
	s := make([]float32, slab*nb)
	workers := runtime.GOMAXPROCS(0)
	for r0 := 0; r0 < x.Rows; r0 += slab {
		r1 := min(x.Rows, r0+slab)
		var wg sync.WaitGroup
		for wk := 0; wk < workers; wk++ {
			wg.Add(1)
			go func(wk int) {
				defer wg.Done()
				row := make([]float32, x.Cols)
				for r := r0 + wk; r < r1; r += workers {
					quant.DequantRow(x.Type, x.Row(r), row)
					i := r - r0
					cuda.QuantizeQ8(row, q[i*x.Cols:(i+1)*x.Cols], s[i*nb:(i+1)*nb])
				}
			}(wk)
		}
		wg.Wait()
		n := r1 - r0
		if err := cuda.Upload(dev, qb, r0*x.Cols, q[:n*x.Cols]); err != nil {
			return nil, err
		}
		if err := cuda.Upload(dev, sb, r0*nb*4, s[:n*nb]); err != nil {
			return nil, err
		}
	}
	return &gpuMat{q: qb, s: sb}, nil
}
