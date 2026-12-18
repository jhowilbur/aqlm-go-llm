package gliner

import (
	"encoding/json"
	"math"
	"os"
	"sync"
	"testing"
	"unicode/utf8"
)

// The model is exported by scripts/gliner_export.py; override the folder with GLINER_MODEL.
const defaultModel = "../models/gliner/gliner_small-v2.1"

func modelDir(t testing.TB) string {
	d := os.Getenv("GLINER_MODEL")
	if d == "" {
		d = defaultModel
	}
	if _, err := os.Stat(d + "/model.safetensors"); err != nil {
		t.Skipf("model not found in %s (run scripts/gliner_export.py)", d)
	}
	return d
}

var (
	loadOnce sync.Once
	loaded   *Model
	loadErr  error
)

func model(t testing.TB) *Model {
	if testing.Short() {
		t.Skip("loads the 600 MB model")
	}
	d := modelDir(t)
	loadOnce.Do(func() { loaded, loadErr = Load(d) })
	if loadErr != nil {
		t.Fatal(loadErr)
	}
	return loaded
}

type oracleCase struct {
	Text      string      `json:"text"`
	Labels    []string    `json:"labels"`
	Words     []string    `json:"words"`
	InputIDs  []int32     `json:"input_ids"`
	WordsMask []int32     `json:"words_mask"`
	TokHead   [][]float32 `json:"token_rep_head"`
	Logits    []float32   `json:"logits"`
	Entities  []struct {
		Start, End int // character (code point) offsets
		Text       string
		Label      string
		Score      float32
	} `json:"entities"`
}

func readOracle(t testing.TB) []oracleCase {
	b, err := os.ReadFile("testdata/oracle.json")
	if err != nil {
		t.Fatal(err)
	}
	var o struct{ Cases []oracleCase }
	if err := json.Unmarshal(b, &o); err != nil {
		t.Fatal(err)
	}
	return o.Cases
}

func TestLogBucketMatchesTransformers(t *testing.T) {
	b, err := os.ReadFile("testdata/buckets.json")
	if err != nil {
		t.Fatal(err)
	}
	var tab struct {
		From    int   `json:"from"`
		Buckets []int `json:"buckets"`
	}
	if err := json.Unmarshal(b, &tab); err != nil {
		t.Fatal(err)
	}
	for i, want := range tab.Buckets {
		rel := tab.From + i
		if got := logBucket(rel, 256, 512); got != want {
			t.Errorf("bucket(%d) = %d, want %d", rel, got, want)
		}
	}
}

func TestSplitWords(t *testing.T) {
	for _, c := range readOracle(t) {
		ws := SplitWords(c.Text)
		if len(ws) != len(c.Words) {
			t.Fatalf("%q: %d words, want %d", c.Text, len(ws), len(c.Words))
		}
		for i, w := range ws {
			if w.Text != c.Words[i] || c.Text[w.Start:w.End] != w.Text {
				t.Fatalf("%q: word %d = %q, want %q", c.Text, i, w.Text, c.Words[i])
			}
		}
	}
	got := SplitWords("state-of-the-art snake_case e\u0301 3½ -x a--b")
	want := []string{"state-of-the-art", "snake_case", "e", "\u0301", "3½", "-", "x", "a", "-", "-", "b"}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i].Text != want[i] {
			t.Fatalf("word %d = %q, want %q", i, got[i].Text, want[i])
		}
	}
}

func TestTokenizer(t *testing.T) {
	tok, err := LoadTokenizer(modelDir(t) + "/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile("testdata/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Word string  `json:"word"`
		IDs  []int32 `json:"ids"`
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		got := tok.EncodeWord(c.Word, nil)
		if !equal(got, c.IDs) {
			t.Errorf("%q: %v, want %v", c.Word, got, c.IDs)
		}
	}
	t.Logf("%d words", len(cases))
}

func equal(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// TestMatchesPython compares token ids, encoder outputs, every span logit and the decoded
// entities with the Python GLiNER on the cases in testdata/oracle.json.
func TestMatchesPython(t *testing.T) {
	m := model(t)
	t.Logf("SIMD kernel: %s", SIMD)
	for _, c := range readOracle(t) {
		in, err := m.BuildInput(c.Text, c.Labels)
		if err != nil {
			t.Fatal(err)
		}
		if !equal(in.IDs, c.InputIDs) {
			t.Fatalf("%q: input ids\n got %v\nwant %v", c.Text, in.IDs, c.InputIDs)
		}
		if !equal(in.WordsMask, c.WordsMask) {
			t.Fatalf("%q: words mask\n got %v\nwant %v", c.Text, in.WordsMask, c.WordsMask)
		}
		tok := m.encode(in.IDs)
		var encErr float64
		for p, row := range c.TokHead {
			for d, v := range row {
				encErr = math.Max(encErr, math.Abs(float64(tok[p*m.D+d]-v)))
			}
		}
		s, err := m.Forward(in)
		if err != nil {
			t.Fatal(err)
		}
		var logitErr float64
		for i, want := range c.Logits {
			got := s.Logits[i]
			if math.IsInf(float64(got), -1) {
				continue // span past the end of the text: masked in both
			}
			logitErr = math.Max(logitErr, math.Abs(float64(got-want)))
		}
		ents := Decode(c.Text, in, s, 0.5)
		t.Logf("%d words, %d tokens: max |Δ| encoder %.2g, logits %.2g, %d entities", len(in.Words), len(in.IDs), encErr, logitErr, len(ents))
		if encErr > 2e-3 || logitErr > 5e-3 {
			t.Errorf("%q: too far from Python (encoder %.3g, logits %.3g)", c.Text, encErr, logitErr)
		}
		if len(ents) != len(c.Entities) {
			t.Errorf("%q: %d entities, want %d: %+v", c.Text, len(ents), len(c.Entities), ents)
			continue
		}
		for i, e := range ents {
			w := c.Entities[i]
			runeStart := utf8.RuneCountInString(c.Text[:e.Start])
			runeEnd := utf8.RuneCountInString(c.Text[:e.End])
			if e.Text != w.Text || e.Label != w.Label || runeStart != w.Start || runeEnd != w.End || math.Abs(float64(e.Score-w.Score)) > 1e-3 {
				t.Errorf("%q: entity %d = %q/%s %.4f [%d,%d), want %q/%s %.4f [%d,%d)", c.Text, i,
					e.Text, e.Label, e.Score, runeStart, runeEnd, w.Text, w.Label, w.Score, w.Start, w.End)
			}
		}
	}
}

func BenchmarkPredict(b *testing.B) {
	m := model(b)
	cs := readOracle(b)
	for _, name := range []struct {
		n string
		i int
	}{{"short", 0}, {"long", len(cs) - 1}} {
		c := cs[name.i]
		b.Run(name.n, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := m.Predict(c.Text, c.Labels, 0.5); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
