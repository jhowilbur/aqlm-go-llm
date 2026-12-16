package quant

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// oracleDir holds rows dequantized by llama.cpp's gguf-py (see
// gguf/oracle_test.go for the real-model cases). Override with
// QUANT_ORACLE_DIR.
func oracleDir() string {
	if d := os.Getenv("QUANT_ORACLE_DIR"); d != "" {
		return d
	}
	return "testdata/quant-oracle"
}

func readF32(t *testing.T, path string) []float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

// TestSyntheticOracle compares DequantRow and Dot against gguf-py's
// dequantize() on random blocks of every block type (no model needed, only
// the oracle files).
func TestSyntheticOracle(t *testing.T) {
	dir := filepath.Join(oracleDir(), "synthetic")
	mb, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Skipf("no synthetic oracle: %v", err)
	}
	var man []struct {
		Type   string `json:"type"`
		TypeID uint32 `json:"type_id"`
		N      int    `json:"n"`
	}
	if err := json.Unmarshal(mb, &man); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(3))
	for _, c := range man {
		typ := Type(c.TypeID)
		if typ.String() != c.Type {
			t.Fatalf("type id %d is %v here, %s in gguf-py", c.TypeID, typ, c.Type)
		}
		raw, err := os.ReadFile(filepath.Join(dir, c.Type+".raw"))
		if err != nil {
			t.Fatal(err)
		}
		want := readF32(t, filepath.Join(dir, c.Type+".f32"))
		got := make([]float32, c.N)
		DequantRow(typ, raw, got)
		maxErr := compareRows(t, c.Type, got, want)
		x := randVec(rng, c.N)
		checkDot(t, c.Type, typ, raw, x, want)
		t.Logf("%-8s max rel err %.2e", c.Type, maxErr)
	}
}

// compareRows fails if got differs from want by more than 1e-6 relative to
// max(|want|, row max|want| * 1e-6).
func compareRows(t *testing.T, label string, got, want []float32) float64 {
	t.Helper()
	var maxAbs float64
	for _, w := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(w)))
	}
	var worst float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		den := math.Max(math.Abs(w), maxAbs*1e-6)
		if den == 0 {
			den = 1
		}
		e := math.Abs(g-w) / den
		if e > worst {
			worst = e
		}
		if e > 1e-6 || math.IsNaN(g) != math.IsNaN(w) {
			t.Fatalf("%s: element %d: got %g want %g (rel err %g)", label, i, g, w, e)
		}
	}
	return worst
}

func checkDot(t *testing.T, label string, typ Type, row []byte, x, want []float32) {
	t.Helper()
	var ref, mag float64
	for i := range x {
		ref += float64(want[i]) * float64(x[i])
		mag += math.Abs(float64(want[i]) * float64(x[i]))
	}
	got := float64(Dot(typ, row, x))
	if math.Abs(got-ref) > 1e-5*mag+1e-30 {
		t.Fatalf("%s: Dot=%g, oracle dot=%g (sum|.|=%g)", label, got, ref, mag)
	}
}
