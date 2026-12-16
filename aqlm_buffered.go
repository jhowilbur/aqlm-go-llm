package main

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// The fast path assumes the AQLM 2x8 layout used by this model:
// M = 2 codebooks, 256 entries each, vectors of 8 weights.
const (
	fastM       = 2
	fastEntries = 256
	fastVecLen  = 8
)

func (l *Layer) isFast2x8() bool {
	return l.M == fastM && l.Entries == fastEntries && l.VectorLength == fastVecLen
}

// transposedCodebooks returns the codebooks laid out as [M][VectorLength][Entries],
// so building a lookup table walks 256 contiguous floats per input element.
// It is computed once per layer.
func (l *Layer) transposedCodebooks() []float32 {
	l.cbOnce.Do(func() {
		t := make([]float32, len(l.Codebooks))
		for m := 0; m < l.M; m++ {
			for code := 0; code < l.Entries; code++ {
				for k := 0; k < l.VectorLength; k++ {
					src := (m*l.Entries+code)*l.VectorLength + k
					dst := (m*l.VectorLength+k)*l.Entries + code
					t[dst] = l.Codebooks[src]
				}
			}
		}
		l.cbT = t
	})
	return l.cbT
}

// buildLUT fills lut[(b*2+m)*256+code] = dot(input block b, codebook m entry code)
// for blocks [start, end).
func buildLUT(input, cbT, lut []float32, start, end int) {
	for b := start; b < end; b++ {
		x := (*[fastVecLen]float32)(input[b*fastVecLen : b*fastVecLen+fastVecLen])
		for m := 0; m < fastM; m++ {
			base := m * fastVecLen * fastEntries
			t0 := (*[fastEntries]float32)(cbT[base+0*fastEntries : base+1*fastEntries])
			t1 := (*[fastEntries]float32)(cbT[base+1*fastEntries : base+2*fastEntries])
			t2 := (*[fastEntries]float32)(cbT[base+2*fastEntries : base+3*fastEntries])
			t3 := (*[fastEntries]float32)(cbT[base+3*fastEntries : base+4*fastEntries])
			t4 := (*[fastEntries]float32)(cbT[base+4*fastEntries : base+5*fastEntries])
			t5 := (*[fastEntries]float32)(cbT[base+5*fastEntries : base+6*fastEntries])
			t6 := (*[fastEntries]float32)(cbT[base+6*fastEntries : base+7*fastEntries])
			t7 := (*[fastEntries]float32)(cbT[base+7*fastEntries : base+8*fastEntries])
			o := (b*fastM + m) * fastEntries
			out := (*[fastEntries]float32)(lut[o : o+fastEntries])
			x0, x1, x2, x3, x4, x5, x6, x7 := x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
			for c := 0; c < fastEntries; c++ {
				out[c] = x0*t0[c] + x1*t1[c] + x2*t2[c] + x3*t3[c] +
					x4*t4[c] + x5*t5[c] + x6*t6[c] + x7*t7[c]
			}
		}
	}
}

// lutTileBlocks is how many input blocks are summed per pass. 64 blocks of
// lookup table is 128 KB, which stays in a core's L2 cache.
const lutTileBlocks = 64

// accumulateRows computes output[r] = scale[r] * sum over blocks of
// lut[block][0][code0] + lut[block][1][code1], for rows [start, end).
// The block range is walked in cache-sized tiles, four rows at a time.
func accumulateRows(codes []uint8, scales, lut, output []float32, numBlocks, start, end int) {
	rowLen := numBlocks * fastM
	for r := start; r < end; r++ {
		output[r] = 0
	}
	for tb := 0; tb < numBlocks; tb += lutTileBlocks {
		te := tb + lutTileBlocks
		if te > numBlocks {
			te = numBlocks
		}
		lt := lut[tb*fastM*fastEntries : te*fastM*fastEntries]
		r := start
		for ; r+4 <= end; r += 4 {
			c0 := codes[(r+0)*rowLen+tb*fastM : (r+0)*rowLen+te*fastM]
			c1 := codes[(r+1)*rowLen+tb*fastM : (r+1)*rowLen+te*fastM]
			c2 := codes[(r+2)*rowLen+tb*fastM : (r+2)*rowLen+te*fastM]
			c3 := codes[(r+3)*rowLen+tb*fastM : (r+3)*rowLen+te*fastM]
			s0, s1, s2, s3 := sumRows4(lt, c0, c1, c2, c3)
			output[r+0] += s0
			output[r+1] += s1
			output[r+2] += s2
			output[r+3] += s3
		}
		for ; r < end; r++ {
			c := codes[r*rowLen+tb*fastM : r*rowLen+te*fastM]
			s, _, _, _ := sumRows4(lt, c, c, c, c)
			output[r] += s
		}
	}
	for r := start; r < end; r++ {
		output[r] *= scales[r]
	}
}

// sumRows4 sums lookups for four code rows over one tile of the lookup table.
func sumRows4(lt []float32, c0, c1, c2, c3 []uint8) (s0, s1, s2, s3 float32) {
	n := len(c0) / fastM
	c1, c2, c3 = c1[:len(c0)], c2[:len(c0)], c3[:len(c0)]
	for b := 0; b < n; b++ {
		blk := (*[fastM * fastEntries]float32)(lt[b*fastM*fastEntries : (b+1)*fastM*fastEntries])
		i := b * fastM
		a0, b0 := c0[i], c0[i+1]
		a1, b1 := c1[i], c1[i+1]
		a2, b2 := c2[i], c2[i+1]
		a3, b3 := c3[i], c3[i+1]
		s0 += blk[a0] + blk[fastEntries+int(b0)]
		s1 += blk[a1] + blk[fastEntries+int(b1)]
		s2 += blk[a2] + blk[fastEntries+int(b2)]
		s3 += blk[a3] + blk[fastEntries+int(b3)]
	}
	return
}

// task is one chunk of work in a parallel phase.
type task struct {
	fn         func(start, end int)
	start, end int
}

// runTasks runs tasks on all CPUs; idle workers pull the next chunk, so a slow
// or busy core does not hold up the others.
func runTasks(tasks []task) {
	workers := runtime.GOMAXPROCS(0)
	if workers > len(tasks) {
		workers = len(tasks)
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= len(tasks) {
					return
				}
				t := tasks[i]
				t.fn(t.start, t.end)
			}
		}()
	}
	wg.Wait()
}

// splitTasks appends chunks of [0, n) (sizes a multiple of align) to tasks,
// about four chunks per CPU for load balancing.
func splitTasks(tasks []task, n, align int, fn func(start, end int)) []task {
	chunk := (n + 4*runtime.GOMAXPROCS(0) - 1) / (4 * runtime.GOMAXPROCS(0))
	chunk = (chunk + align - 1) / align * align
	if chunk == 0 {
		chunk = align
	}
	for s := 0; s < n; s += chunk {
		e := s + chunk
		if e > n {
			e = n
		}
		tasks = append(tasks, task{fn, s, e})
	}
	return tasks
}

// MatVecJob is one AQLM matrix-vector product: Output = Layer * Input.
type MatVecJob struct {
	Layer  *Layer
	Input  []float32
	Output []float32
}

// MultiMatVec runs several AQLM matrix-vector products together, in two
// parallel phases (build lookup tables, then accumulate rows). lut is scratch
// space shared by the jobs and is grown if too small; the (possibly new) buffer
// is returned. Jobs must be independent: no job may read another job's Output.
// Layers that are not 2x8 are computed first with the generic kernel.
func MultiMatVec(jobs []MatVecJob, lut []float32) []float32 {
	need := 0
	for _, j := range jobs {
		need += len(j.Input) / fastVecLen * fastM * fastEntries
	}
	if len(lut) < need {
		lut = make([]float32, need)
	}
	luts := make([][]float32, len(jobs))
	off := 0
	var build, acc []task
	for i, j := range jobs {
		if !j.Layer.isFast2x8() {
			j.Layer.ParallelMatVec(j.Input, j.Output)
			continue
		}
		numBlocks := len(j.Input) / fastVecLen
		size := numBlocks * fastM * fastEntries
		luts[i] = lut[off : off+size]
		off += size
		l, in, out, lt := j.Layer, j.Input, j.Output, luts[i]
		cbT := l.transposedCodebooks()
		build = splitTasks(build, numBlocks, 1, func(s, e int) { buildLUT(in, cbT, lt, s, e) })
		acc = splitTasks(acc, len(out), 4, func(s, e int) {
			accumulateRows(l.Codes, l.Scales, lt, out, numBlocks, s, e)
		})
	}
	runTasks(build)
	runTasks(acc)
	return lut
}

// ParallelMatVecBuffered performs output = W * input for an AQLM layer, using lut
// as scratch space for the lookup tables (allocated if too small).
func (l *Layer) ParallelMatVecBuffered(input []float32, output []float32, lut []float32) {
	MultiMatVec([]MatVecJob{{l, input, output}}, lut)
}
