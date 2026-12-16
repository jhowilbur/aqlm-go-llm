package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"aqlm-inference/quant"
)

// writer builds small GGUF files for tests.
type writer struct{ bytes.Buffer }

func (w *writer) u32(v uint32) { binary.Write(&w.Buffer, binary.LittleEndian, v) }
func (w *writer) u64(v uint64) { binary.Write(&w.Buffer, binary.LittleEndian, v) }
func (w *writer) str(s string) { w.u64(uint64(len(s))); w.WriteString(s) }
func (w *writer) kv(key string, vt uint32, val any) {
	w.str(key)
	w.u32(vt)
	w.val(vt, val)
}
func (w *writer) val(vt uint32, val any) {
	switch vt {
	case typeString:
		w.str(val.(string))
	case typeArray:
		a := val.(arr)
		w.u32(a.et)
		w.u64(uint64(len(a.items)))
		for _, it := range a.items {
			w.val(a.et, it)
		}
	default:
		binary.Write(&w.Buffer, binary.LittleEndian, val)
	}
}

type arr struct {
	et    uint32
	items []any
}

type tdesc struct {
	name string
	typ  quant.Type
	dims []int
	data []byte
}

func buildGGUF(t *testing.T, path string, align int, kvs func(w *writer) int, tensors []tdesc) {
	t.Helper()
	var w writer
	w.u32(magic)
	w.u32(3)
	w.u64(uint64(len(tensors)))
	var kvb writer
	n := kvs(&kvb)
	w.u64(uint64(n))
	w.Write(kvb.Bytes())
	off := 0
	offs := make([]int, len(tensors))
	for i, td := range tensors {
		w.str(td.name)
		w.u32(uint32(len(td.dims)))
		for _, d := range td.dims {
			w.u64(uint64(d))
		}
		w.u32(uint32(td.typ))
		offs[i] = off
		w.u64(uint64(off))
		off += (len(td.data) + align - 1) / align * align
	}
	for w.Len()%align != 0 {
		w.WriteByte(0)
	}
	base := w.Len()
	for i, td := range tensors {
		for w.Len() < base+offs[i] {
			w.WriteByte(0)
		}
		w.Write(td.data)
	}
	if err := os.WriteFile(path, w.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func f32bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func q8block(d uint16, q func(j int) int8) []byte {
	b := make([]byte, 34)
	binary.LittleEndian.PutUint16(b, d)
	for j := 0; j < 32; j++ {
		b[2+j] = byte(q(j))
	}
	return b
}

func TestOpenSynthetic(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "m.gguf")
	// 2-D F32 tensor: 4 cols x 3 rows.
	f32 := make([]float32, 12)
	for i := range f32 {
		f32[i] = float32(i)
	}
	// 3-D Q8_0 expert tensor: cols=32, rows=2, experts=3; value = expert*100 + row*10 + j%5.
	var q8 []byte
	for e := 0; e < 3; e++ {
		for r := 0; r < 2; r++ {
			q8 = append(q8, q8block(0x3C00, func(j int) int8 { return int8(e*30 + r*10 + j%5) })...)
		}
	}
	buildGGUF(t, path, 64, func(w *writer) int {
		w.kv("general.architecture", typeString, "test")
		w.kv("general.alignment", typeUint32, uint32(64))
		w.kv("u8", typeUint8, uint8(7))
		w.kv("i16", typeInt16, int16(-3))
		w.kv("f32", typeFloat32, float32(1.5))
		w.kv("f64", typeFloat64, float64(2.25))
		w.kv("b", typeBool, uint8(1))
		w.kv("i64", typeInt64, int64(-9))
		w.kv("toks", typeArray, arr{typeString, []any{"a", "bc", ""}})
		w.kv("tt", typeArray, arr{typeInt32, []any{int32(1), int32(3), int32(-1)}})
		w.kv("bools", typeArray, arr{typeBool, []any{uint8(1), uint8(0)}})
		w.kv("floats", typeArray, arr{typeFloat32, []any{float32(0.5), float32(-1)}})
		w.kv("nested", typeArray, arr{typeArray, []any{arr{typeUint8, []any{uint8(1)}}}})
		return 13
	}, []tdesc{
		{"w2d", quant.F32, []int{4, 3}, f32bytes(f32)},
		{"exps", quant.Q8_0, []int{32, 2, 3}, q8},
	})

	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Alignment != 64 || f.Version != 3 || len(f.Tensors) != 2 {
		t.Fatalf("align %d version %d tensors %d", f.Alignment, f.Version, len(f.Tensors))
	}
	if v, ok := f.Uint("u8"); !ok || v != 7 {
		t.Error("u8", v, ok)
	}
	if _, ok := f.Uint("i16"); ok {
		t.Error("negative i16 must not be a Uint")
	}
	if v, ok := f.Int("i16"); !ok || v != -3 {
		t.Error("i16", v)
	}
	if v, ok := f.Int("i64"); !ok || v != -9 {
		t.Error("i64", v)
	}
	if v, ok := f.Float("f32"); !ok || v != 1.5 {
		t.Error("f32", v)
	}
	if v, ok := f.Float("f64"); !ok || v != 2.25 {
		t.Error("f64", v)
	}
	if v, ok := f.Bool("b"); !ok || !v {
		t.Error("bool")
	}
	if s, ok := f.String("general.architecture"); !ok || s != "test" {
		t.Error("string")
	}
	if !reflect.DeepEqual(f.Strings("toks"), []string{"a", "bc", ""}) {
		t.Error("toks", f.Strings("toks"))
	}
	if !reflect.DeepEqual(f.Int32s("tt"), []int32{1, 3, -1}) {
		t.Error("tt", f.Int32s("tt"))
	}
	if f.Uints("tt") != nil {
		t.Error("Uints of negative array must be nil")
	}
	if !reflect.DeepEqual(f.Uints("bools"), []uint64{1, 0}) {
		t.Error("bools", f.Uints("bools"))
	}
	if !reflect.DeepEqual(f.Floats("floats"), []float64{0.5, -1}) {
		t.Error("floats", f.Floats("floats"))
	}
	if _, ok := f.KV["nested"].([]any); !ok {
		t.Errorf("nested %T", f.KV["nested"])
	}
	if f.Keys[0] != "general.architecture" || len(f.Keys) != 13 {
		t.Error("keys", f.Keys)
	}

	w2 := f.Tensors["w2d"]
	if w2.Rows() != 3 || w2.Cols() != 4 || w2.RowBytes() != 16 || w2.Offset%64 != 0 {
		t.Fatalf("w2d rows %d cols %d rb %d off %d", w2.Rows(), w2.Cols(), w2.RowBytes(), w2.Offset)
	}
	if got := w2.Dequant(); !reflect.DeepEqual(got, f32) {
		t.Errorf("w2d %v", got)
	}
	ex := f.Tensors["exps"]
	if ex.NumExperts() != 3 || ex.Elements() != 192 || ex.Offset%64 != 0 {
		t.Fatal("exps shape")
	}
	data, rows, cols := ex.Expert(2)
	if rows != 2 || cols != 32 || len(data) != 2*34 {
		t.Fatalf("expert dims %d %d %d", rows, cols, len(data))
	}
	y := make([]float32, 32)
	quant.DequantRow(ex.Type, data[34:], y)
	if y[0] != 70 || y[4] != 74 {
		t.Errorf("expert 2 row 1: %v", y[:5])
	}
	if !bytes.Equal(ex.Row(5), data[34:]) {
		t.Error("Row(5) != Expert(2) row 1")
	}
}

func TestOpenSplit(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "model")
	p1 := base + "-00001-of-00002.gguf"
	p2 := base + "-00002-of-00002.gguf"
	buildGGUF(t, p1, 32, func(w *writer) int {
		w.kv("general.architecture", typeString, "x")
		w.kv("split.no", typeUint16, uint16(0))
		w.kv("split.count", typeUint16, uint16(2))
		w.kv("split.tensors.count", typeInt32, int32(2))
		return 4
	}, []tdesc{{"a", quant.F32, []int{2}, f32bytes([]float32{1, 2})}})
	buildGGUF(t, p2, 32, func(w *writer) int {
		w.kv("split.no", typeUint16, uint16(1))
		w.kv("split.count", typeUint16, uint16(2))
		w.kv("split.tensors.count", typeInt32, int32(2))
		return 3
	}, []tdesc{{"b", quant.F32, []int{3}, f32bytes([]float32{3, 4, 5})}})
	for _, p := range []string{p1, p2} {
		f, err := Open(p)
		if err != nil {
			t.Fatal(err)
		}
		if len(f.Paths) != 2 || f.Tensors["b"].Split != 1 || f.Tensors["a"].Split != 0 {
			t.Fatalf("split open via %s: %v", p, f.Paths)
		}
		if got := f.Tensors["b"].Dequant(); !reflect.DeepEqual(got, []float32{3, 4, 5}) {
			t.Error(got)
		}
		if v, _ := f.Uint("split.no"); v != 0 {
			t.Error("first file's KV must win")
		}
		f.Close()
	}
	os.Remove(p2)
	if _, err := Open(p1); err == nil {
		t.Error("missing split part must fail")
	}
}

func TestOpenErrors(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad.gguf")
	os.WriteFile(bad, []byte("NOPE0000000000000000000000000000"), 0o644)
	if _, err := Open(bad); err == nil {
		t.Error("bad magic accepted")
	}
	// Truncated: header claims a tensor whose data is missing.
	p := filepath.Join(dir, "trunc.gguf")
	buildGGUF(t, p, 32, func(w *writer) int { return 0 }, []tdesc{{"a", quant.F32, []int{2}, nil}})
	if _, err := Open(p); err == nil {
		t.Error("tensor beyond EOF accepted")
	}
	// Header cut in the middle of a string.
	var w writer
	w.u32(magic)
	w.u32(3)
	w.u64(0)
	w.u64(1)
	w.u64(1000)
	w.WriteString("abc")
	os.WriteFile(p, w.Bytes(), 0o644)
	if _, err := Open(p); err == nil {
		t.Error("short string accepted")
	}
}
