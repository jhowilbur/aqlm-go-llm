package qwen4

import (
	"encoding/json"
	"math"
	"os"
	"testing"
	"time"
)

// Default model location, relative to this package; override with QWEN4_MODEL.
const defaultModel = "../models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"

type oracleCase struct {
	Name      string `json:"name"`
	PromptIDs []int  `json:"prompt_ids"`
	Steps     []struct {
		ID      int     `json:"id"`
		Token   string  `json:"token"`
		Logprob float64 `json:"logprob"`
		Top     []struct {
			ID      int     `json:"id"`
			Logprob float64 `json:"logprob"`
		} `json:"top"`
	} `json:"steps"`
}

func modelPath(t *testing.T) string {
	if testing.Short() {
		t.Skip("loads the 23 GB model")
	}
	p := os.Getenv("QWEN4_MODEL")
	if p == "" {
		p = defaultModel
	}
	if _, err := os.Stat(p); err != nil {
		t.Skipf("model not found: %s", p)
	}
	return p
}

func logSoftmax(logits []float32, id int) float64 {
	maxV := logits[0]
	for _, v := range logits {
		if v > maxV {
			maxV = v
		}
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v - maxV))
	}
	return float64(logits[id]-maxV) - math.Log(sum)
}

func argmax(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

// TestMatchesLlamaCpp feeds the oracle prompts (token ids from llama.cpp) and the oracle's own greedy
// continuation, and checks that the Go model picks the same token at every step.
func TestMatchesLlamaCpp(t *testing.T) {
	path := modelPath(t)
	raw, err := os.ReadFile("testdata/oracle.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []oracleCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	maybeGPU(t, m)

	maxSteps := 8
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			s := m.NewState()
			start := time.Now()
			var logits []float32
			for _, id := range c.PromptIDs {
				logits = m.Forward(s, id)
			}
			t.Logf("prefill %d tokens in %v", len(c.PromptIDs), time.Since(start).Round(time.Millisecond))
			mismatches := 0
			for i, st := range c.Steps {
				if i >= maxSteps {
					break
				}
				got := argmax(logits)
				lp := logSoftmax(logits, st.ID)
				t.Logf("step %d: oracle %d %q (logprob %.3f), go argmax %d, go logprob of oracle token %.3f",
					i, st.ID, st.Token, st.Logprob, got, lp)
				// both engines quantize differently, so a near tie may flip; anything else is a bug
				if gap := logSoftmax(logits, got) - lp; got != st.ID && gap > 0.25 {
					mismatches++
				} else if got != st.ID {
					t.Logf("step %d: near tie (%.3f nats), accepted", i, gap)
				}
				if math.Abs(lp-float64(st.Logprob)) > 0.5 {
					t.Errorf("step %d: logprob of the oracle token is %.3f here, %.3f in llama.cpp", i, lp, st.Logprob)
				}
				logits = m.Forward(s, st.ID)
			}
			if mismatches > 0 {
				t.Errorf("%d of %d steps disagree with llama.cpp", mismatches, min(maxSteps, len(c.Steps)))
			}
		})
	}
}
