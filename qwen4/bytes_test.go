package qwen4

import (
	"fmt"
	"sort"
	"testing"
)

// TestDenseBytes lists the dense matrices by type: bytes read per token as int8 on the GPU and in
// their GGUF format (needs the model).
func TestDenseBytes(t *testing.T) {
	m := testModel(t, modelPath(t))
	type agg struct {
		n          int
		q8, native int64
	}
	by := map[string]*agg{}
	for _, x := range m.w.denseMats() {
		k := fmt.Sprint(x.Type)
		if by[k] == nil {
			by[k] = &agg{}
		}
		a := by[k]
		a.n++
		a.q8 += int64(x.Rows*x.Cols) * 9 / 8
		a.native += int64(len(x.Data))
	}
	var keys []string
	for k := range by {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var q8, nat int64
	for _, k := range keys {
		a := by[k]
		t.Logf("%-8s %3d matrices: int8 %6.0f MB, native %6.0f MB", k, a.n, float64(a.q8)/1e6, float64(a.native)/1e6)
		q8 += a.q8
		nat += a.native
	}
	t.Logf("total: int8 %.0f MB, native %.0f MB per token", float64(q8)/1e6, float64(nat)/1e6)
}
