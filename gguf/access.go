package gguf

import (
	"fmt"
	"math"
	"syscall"
	"unsafe"

	"aqlm-inference/quant"
)

// ---- metadata getters ----

func toUint(v any) (uint64, bool) {
	switch x := v.(type) {
	case uint8:
		return uint64(x), true
	case uint16:
		return uint64(x), true
	case uint32:
		return uint64(x), true
	case uint64:
		return x, true
	case int8:
		return uint64(x), x >= 0
	case int16:
		return uint64(x), x >= 0
	case int32:
		return uint64(x), x >= 0
	case int64:
		return uint64(x), x >= 0
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	}
	return 0, false
}

func toInt(v any) (int64, bool) {
	switch x := v.(type) {
	case int8:
		return int64(x), true
	case int16:
		return int64(x), true
	case int32:
		return int64(x), true
	case int64:
		return x, true
	case uint64:
		return int64(x), x <= math.MaxInt64
	}
	u, ok := toUint(v)
	return int64(u), ok
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float32:
		return float64(x), true
	case float64:
		return x, true
	}
	if i, ok := toInt(v); ok {
		return float64(i), true
	}
	return 0, false
}

// Uint returns a non-negative integer (or bool as 0/1) metadata value.
func (f *File) Uint(key string) (uint64, bool) { return toUint(f.KV[key]) }

// Int returns an integer metadata value of any integer type.
func (f *File) Int(key string) (int64, bool) { return toInt(f.KV[key]) }

// Float returns a float (or integer) metadata value as float64.
func (f *File) Float(key string) (float64, bool) { return toFloat(f.KV[key]) }

// String returns a string metadata value.
func (f *File) String(key string) (string, bool) {
	s, ok := f.KV[key].(string)
	return s, ok
}

// Bool returns a bool metadata value.
func (f *File) Bool(key string) (bool, bool) {
	b, ok := f.KV[key].(bool)
	return b, ok
}

// Uints returns an array of any integer type (bools as 0/1) as []uint64.
// A scalar integer is returned as a one-element slice. It returns nil if the
// key is missing or holds negative or non-integer values.
func (f *File) Uints(key string) []uint64 {
	v, ok := f.KV[key]
	if !ok {
		return nil
	}
	if u, ok := toUint(v); ok {
		return []uint64{u}
	}
	out, ok := mapSlice(v, toUint)
	if !ok {
		return nil
	}
	return out
}

// Ints returns an array of any integer type as []int64 (nil if missing).
func (f *File) Ints(key string) []int64 {
	v, ok := f.KV[key]
	if !ok {
		return nil
	}
	if i, ok := toInt(v); ok {
		return []int64{i}
	}
	out, ok := mapSlice(v, toInt)
	if !ok {
		return nil
	}
	return out
}

// Int32s returns an integer array as []int32 (e.g. tokenizer.ggml.token_type).
func (f *File) Int32s(key string) []int32 {
	if x, ok := f.KV[key].([]int32); ok {
		return x
	}
	in := f.Ints(key)
	if in == nil {
		return nil
	}
	out := make([]int32, len(in))
	for i, v := range in {
		if v < math.MinInt32 || v > math.MaxInt32 {
			return nil
		}
		out[i] = int32(v)
	}
	return out
}

// Floats returns a numeric array (or scalar) as []float64 (nil if missing).
func (f *File) Floats(key string) []float64 {
	v, ok := f.KV[key]
	if !ok {
		return nil
	}
	if x, ok := toFloat(v); ok {
		return []float64{x}
	}
	out, ok := mapSlice(v, toFloat)
	if !ok {
		return nil
	}
	return out
}

// Strings returns a string array (nil if missing or not strings).
func (f *File) Strings(key string) []string {
	s, _ := f.KV[key].([]string)
	return s
}

func mapSlice[T any](v any, conv func(any) (T, bool)) ([]T, bool) {
	var n int
	var get func(i int) any
	switch x := v.(type) {
	case []uint8:
		n, get = len(x), func(i int) any { return x[i] }
	case []int8:
		n, get = len(x), func(i int) any { return x[i] }
	case []uint16:
		n, get = len(x), func(i int) any { return x[i] }
	case []int16:
		n, get = len(x), func(i int) any { return x[i] }
	case []uint32:
		n, get = len(x), func(i int) any { return x[i] }
	case []int32:
		n, get = len(x), func(i int) any { return x[i] }
	case []uint64:
		n, get = len(x), func(i int) any { return x[i] }
	case []int64:
		n, get = len(x), func(i int) any { return x[i] }
	case []float32:
		n, get = len(x), func(i int) any { return x[i] }
	case []float64:
		n, get = len(x), func(i int) any { return x[i] }
	case []bool:
		n, get = len(x), func(i int) any { return x[i] }
	default:
		return nil, false
	}
	out := make([]T, n)
	for i := 0; i < n; i++ {
		c, ok := conv(get(i))
		if !ok {
			return nil, false
		}
		out[i] = c
	}
	return out, true
}

// ---- tensor accessors ----

// Elements returns the total number of elements.
func (t *Tensor) Elements() int {
	n := 1
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// Rows returns the number of rows (all dims but the first, multiplied).
func (t *Tensor) Rows() int { return t.Elements() / t.Dims[0] }

// Cols returns the row length Dims[0].
func (t *Tensor) Cols() int { return t.Dims[0] }

// RowBytes returns the byte size of one row.
func (t *Tensor) RowBytes() int { return quant.RowBytes(t.Type, t.Dims[0]) }

// Row returns the bytes of row i (counting across all higher dims).
func (t *Tensor) Row(i int) []byte {
	rb := t.RowBytes()
	return t.Data[i*rb : (i+1)*rb : (i+1)*rb]
}

// NumExperts returns Dims[2] for a 3-D tensor, or 1.
func (t *Tensor) NumExperts() int {
	if len(t.Dims) >= 3 {
		return t.Dims[2]
	}
	return 1
}

// Expert returns the [rows, cols] matrix of expert e of a 3-D expert tensor
// with ggml dims [cols, rows, n_expert]: rows consecutive rows of cols
// elements, ready for quant.MatVec(t.Type, data, rows, cols, x, out).
func (t *Tensor) Expert(e int) (data []byte, rows, cols int) {
	if len(t.Dims) != 3 {
		panic(fmt.Sprintf("gguf: tensor %s has %d dims, Expert needs 3", t.Name, len(t.Dims)))
	}
	if e < 0 || e >= t.Dims[2] {
		panic(fmt.Sprintf("gguf: tensor %s: expert %d out of range [0,%d)", t.Name, e, t.Dims[2]))
	}
	cols, rows = t.Dims[0], t.Dims[1]
	sz := rows * quant.RowBytes(t.Type, cols)
	return t.Data[e*sz : (e+1)*sz : (e+1)*sz], rows, cols
}

// Dequant returns the whole tensor dequantized to float32 (allocates
// Elements()*4 bytes; meant for small tensors such as norms and biases).
func (t *Tensor) Dequant() []float32 {
	out := make([]float32, t.Elements())
	cols := t.Dims[0]
	for r := 0; r < t.Rows(); r++ {
		quant.DequantRow(t.Type, t.Row(r), out[r*cols:(r+1)*cols])
	}
	return out
}

// Tensor returns the named tensor or an error naming it.
func (f *File) Tensor(name string) (*Tensor, error) {
	t, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("gguf: tensor %q not found", name)
	}
	return t, nil
}

// AdviseRandom tells the kernel that t's data will be read at random, so page faults on it
// do not read ahead. Use it for large tables read a few rows at a time.
func (t *Tensor) AdviseRandom() error {
	return advise(t.Data, syscall.MADV_RANDOM)
}

// Populate maps b's pages, which must lie inside a file mapping, into the page tables now
// (MADV_POPULATE_READ, Linux 5.14+), reading them from disk if they are not cached. Touching a
// mapped page for the first time costs a fault per 4 KiB page: copying a cold 0.8 MB expert out
// of the mapping runs at ~4.6 GB/s instead of ~26 GB/s.
func Populate(b []byte) error {
	return advise(b, 22 /* MADV_POPULATE_READ */)
}

// advise applies madvise to the pages spanned by b, which must lie inside a mapping.
func advise(b []byte, advice int) error {
	if len(b) == 0 {
		return nil
	}
	page := syscall.Getpagesize()
	head := int(uintptr(unsafe.Pointer(&b[0])) & uintptr(page-1))
	n := (head + len(b) + page - 1) &^ (page - 1)
	start := unsafe.Add(unsafe.Pointer(&b[0]), -head)
	return syscall.Madvise(unsafe.Slice((*byte)(start), n), advice)
}
