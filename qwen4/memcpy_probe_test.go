package qwen4

import (
	"math/rand"
	"testing"
	"time"
)

// TestExpertCopySpeed times copying experts out of the mapped model file: first touch of each
// expert in this process, then the same experts again.
func TestExpertCopySpeed(t *testing.T) {
	m := testModel(t, modelPath(t))
	lw := &m.w.layers[10]
	x := lw.gateExps
	buf := make([]byte, 3*x.perExpt+lw.downExps.perExpt)
	rng := rand.New(rand.NewSource(1))
	exps := rng.Perm(x.N)[:64]
	run := func() (time.Duration, int) {
		start := time.Now()
		n := 0
		for _, e := range exps {
			for _, ex := range []*Experts{lw.gateExps, lw.upExps, lw.downExps} {
				n += copy(buf, ex.Data[e*ex.perExpt:(e+1)*ex.perExpt])
			}
		}
		return time.Since(start), n
	}
	for i := 0; i < 3; i++ {
		d, n := run()
		t.Logf("pass %d: %d experts, %.1f MB in %v = %.1f GB/s (%.0f µs/expert)", i, len(exps), float64(n)/1e6, d, float64(n)/d.Seconds()/1e9, float64(d.Microseconds())/float64(len(exps)))
	}
}
