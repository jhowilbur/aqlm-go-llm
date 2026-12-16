package qwen4

import (
	"fmt"
	"os"
	"testing"
)

// TestDumpActivations prints the first and last three values of named activations for the last
// prompt token, in the same layout as llama-eval-callback, for side-by-side comparison.
func TestDumpActivations(t *testing.T) {
	if os.Getenv("QWEN4_DUMP") == "" {
		t.Skip("set QWEN4_DUMP=1")
	}
	m, err := Load(modelPath(t))
	if err != nil {
		t.Fatal(err)
	}
	s := m.NewState()
	ids := []int{760, 6511, 314, 9338, 369}
	for i, id := range ids {
		if i == len(ids)-1 {
			Debug = func(name string, il int, v []float32) {
				var sum float64
				for _, x := range v {
					sum += float64(x)
				}
				fmt.Printf("%-14s %3d  [%9.4f %9.4f %9.4f ... %9.4f %9.4f %9.4f] sum=%.4f\n", name, il, v[0], v[1], v[2], v[len(v)-3], v[len(v)-2], v[len(v)-1], sum)
			}
		}
		logits := m.Forward(s, id)
		if i == len(ids)-1 {
			Debug("result_output", -1, logits)
		}
	}
	Debug = nil
}
