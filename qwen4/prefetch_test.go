package qwen4

import (
	"encoding/json"
	"os"
	"testing"
)

// TestPrefetchAccuracy measures how well layer l+1's experts can be predicted early, by applying
// layer l+1's router to an input that exists before layer l+1's FFN runs:
//
//	ffn-1:  layer l's mixed FFN input   (known one FFN + one attention block ahead)
//	attn-0: layer l+1's mixed attention input (known one attention block ahead)
//
// recall@k = |predicted top-k ∩ actual top-NExpertUsed| / NExpertUsed. Predicting more than
// NExpertUsed experts (k > 8) trades PCIe bandwidth for recall.
func TestPrefetchAccuracy(t *testing.T) {
	path := modelPath(t)
	raw, err := os.ReadFile("testdata/oracle.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []oracleCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	m := testModel(t, path)
	c := m.Config
	L := c.NLayer
	ks := []int{c.NExpertUsed, 2 * c.NExpertUsed, 3 * c.NExpertUsed}
	route := make([]float32, c.NExpert)
	routerTop := func(il int, x []float32, k int) []int {
		m.Backend.MatVec(m.w.layers[il].gateInp, x, route)
		softmaxInPlace(route)
		return append([]int(nil), topK(route, k)...)
	}
	attnIn := make([][]float32, L)
	ffnIn := make([][]float32, L)
	// missCover[i]: of the experts that miss the GPU cache, how many layer l-1's prediction with
	// ks[i] experts would have brought in ahead of time (counted only with the GPU backend)
	g, _ := m.Backend.(*GPUBackend)
	var misses float64
	var missCover []float64
	traceBlock = func(il int, ffn bool, x []float32) {
		dst := &attnIn[il]
		if ffn {
			dst = &ffnIn[il]
		}
		*dst = append((*dst)[:0], x...)
		if !ffn || il == 0 || g == nil {
			return
		}
		ge := g.iq[&m.w.layers[il]]
		if ge == nil {
			return
		}
		for _, e := range routerTop(il, x, c.NExpertUsed) {
			if ge.slotOf[e] >= 0 {
				continue
			}
			misses++
			for i, k := range ks {
				for _, p := range routerTop(il, ffnIn[il-1], k) {
					if p == e {
						missCover[i]++
						break
					}
				}
			}
		}
	}
	defer func() { traceBlock = nil }()
	missCover = make([]float64, len(ks))

	type acc struct{ hit, total float64 }
	res := map[string][]acc{"ffn-1": make([]acc, len(ks)), "attn-0": make([]acc, len(ks))}
	perLayer := make([]acc, L) // ffn-1 recall@NExpertUsed per target layer
	score := func(pred, actual []int) float64 {
		in := map[int]bool{}
		for _, e := range actual {
			in[e] = true
		}
		n := 0
		for _, e := range pred {
			if in[e] {
				n++
			}
		}
		return float64(n)
	}
	tokens := 0
	step := func() {
		tokens++
		for l := 1; l < L; l++ {
			actual := routerTop(l, ffnIn[l], c.NExpertUsed)
			for i, k := range ks {
				h := score(routerTop(l, ffnIn[l-1], k), actual)
				res["ffn-1"][i].hit += h
				res["ffn-1"][i].total += float64(c.NExpertUsed)
				if i == 0 {
					perLayer[l].hit += h
					perLayer[l].total += float64(c.NExpertUsed)
				}
				res["attn-0"][i].hit += score(routerTop(l, attnIn[l], k), actual)
				res["attn-0"][i].total += float64(c.NExpertUsed)
			}
		}
	}
	maxSteps := 32
	if testing.Short() {
		maxSteps = 4
	}
	for _, cs := range cases {
		s := m.NewState()
		for _, id := range cs.PromptIDs {
			m.Forward(s, id)
			step()
		}
		for i, st := range cs.Steps {
			if i >= maxSteps {
				break
			}
			m.Forward(s, st.ID)
			step()
		}
	}
	for _, name := range []string{"ffn-1", "attn-0"} {
		for i, k := range ks {
			a := res[name][i]
			t.Logf("%-6s recall@%-2d = %.1f%%", name, k, 100*a.hit/a.total)
		}
	}
	line := ""
	for l := 1; l < L; l++ {
		line += " " + itoa(int(100*perLayer[l].hit/perLayer[l].total+0.5))
	}
	t.Logf("ffn-1 recall@%d per layer 1..%d (%%):%s", c.NExpertUsed, L-1, line)
	if misses > 0 {
		for i, k := range ks {
			t.Logf("cache misses caught by a %d-expert prefetch from layer l-1: %.1f%% of %.0f", k, 100*missCover[i]/misses, misses)
		}
	}
	t.Logf("%d tokens, %d layers, %d experts (%d used)", tokens, L, c.NExpert, c.NExpertUsed)
}

func itoa(v int) string {
	b, _ := json.Marshal(v)
	return string(b)
}
