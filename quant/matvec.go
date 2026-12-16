package quant

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
)

// minRowsPerChunk bounds the work unit size so tiny matrices do not pay for
// many goroutines.
const minRowsPerChunk = 8

// MatVec computes out[r] = Dot(w row r, x) for r in [0, rows). w holds rows
// consecutive rows of cols elements of type t (RowBytes(t, cols) bytes each),
// len(x) must be >= cols and len(out) >= rows. Rows are processed in
// parallel on up to runtime.GOMAXPROCS(0) goroutines that pull chunks of
// rows from a shared atomic counter.
func MatVec(t Type, w []byte, rows, cols int, x, out []float32) {
	rb := RowBytes(t, cols)
	if len(w) < rows*rb {
		panic(fmt.Sprintf("quant: MatVec %v: w has %d bytes, need %d", t, len(w), rows*rb))
	}
	if len(x) < cols || len(out) < rows {
		panic(fmt.Sprintf("quant: MatVec: len(x)=%d len(out)=%d for %dx%d", len(x), len(out), rows, cols))
	}
	if rows == 0 {
		return
	}
	x = x[:cols]
	dot := dotKernel(t)
	// Types with per-sub-block mins need the sums of x per 32 elements;
	// compute them once for all rows.
	switch t {
	case Q4_K, Q5_K:
		xsum := make([]float32, cols/32)
		sums32(x, xsum)
		k := dotQ4_KSums
		if t == Q5_K {
			k = dotQ5_KSums
		}
		dot = func(row []byte, x []float32) float32 { return k(row, x, xsum) }
	}

	workers := runtime.GOMAXPROCS(0)
	// Aim for ~4 chunks per worker for load balance, but keep chunks big
	// enough to amortize the atomic add.
	chunk := rows / (workers * 4)
	if chunk < minRowsPerChunk {
		chunk = minRowsPerChunk
	}
	nChunks := (rows + chunk - 1) / chunk
	if workers > nChunks {
		workers = nChunks
	}
	if workers <= 1 {
		for r := 0; r < rows; r++ {
			out[r] = dot(w[r*rb:(r+1)*rb], x)
		}
		return
	}

	var next atomic.Int64
	run := func() {
		for {
			c := int(next.Add(1) - 1)
			if c >= nChunks {
				return
			}
			r0 := c * chunk
			r1 := r0 + chunk
			if r1 > rows {
				r1 = rows
			}
			for r := r0; r < r1; r++ {
				out[r] = dot(w[r*rb:(r+1)*rb], x)
			}
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for i := 0; i < workers-1; i++ {
		go func() {
			defer wg.Done()
			run()
		}()
	}
	run()
	wg.Wait()
}
