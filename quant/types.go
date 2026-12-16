// Package quant implements ggml tensor types: block layouts, dequantization
// and fused dequantize-and-dot kernels for CPU inference, in pure Go.
//
// Block layouts, lookup grids and dequantization logic follow llama.cpp
// (ggml/src/ggml-common.h and ggml/src/ggml-quants.c, release b13171).
package quant

import "fmt"

// Type is a ggml tensor element type id, as stored in GGUF tensor infos.
type Type uint32

// ggml type ids.
const (
	F32     Type = 0
	F16     Type = 1
	Q4_0    Type = 2
	Q4_1    Type = 3
	Q5_0    Type = 6
	Q5_1    Type = 7
	Q8_0    Type = 8
	Q8_1    Type = 9
	Q2_K    Type = 10
	Q3_K    Type = 11
	Q4_K    Type = 12
	Q5_K    Type = 13
	Q6_K    Type = 14
	Q8_K    Type = 15
	IQ2_XXS Type = 16
	IQ2_XS  Type = 17
	IQ3_XXS Type = 18
	IQ1_S   Type = 19
	IQ4_NL  Type = 20
	IQ3_S   Type = 21
	IQ2_S   Type = 22
	IQ4_XS  Type = 23
	I8      Type = 24
	I16     Type = 25
	I32     Type = 26
	I64     Type = 27
	F64     Type = 28
	IQ1_M   Type = 29
	BF16    Type = 30
	TQ1_0   Type = 34
	TQ2_0   Type = 35
	MXFP4   Type = 39
	NVFP4   Type = 40
	Q1_0    Type = 41
	Q2_0    Type = 42
	F8_E4M3 Type = 43
)

// QK_K is the super-block size of the k-quants and i-quants.
const QK_K = 256

type typeInfo struct {
	name      string
	blockSize int // elements per block
	typeSize  int // bytes per block
}

var typeInfos = map[Type]typeInfo{
	F32:     {"F32", 1, 4},
	F16:     {"F16", 1, 2},
	Q4_0:    {"Q4_0", 32, 18},
	Q4_1:    {"Q4_1", 32, 20},
	Q5_0:    {"Q5_0", 32, 22},
	Q5_1:    {"Q5_1", 32, 24},
	Q8_0:    {"Q8_0", 32, 34},
	Q8_1:    {"Q8_1", 32, 36},
	Q2_K:    {"Q2_K", QK_K, 84},
	Q3_K:    {"Q3_K", QK_K, 110},
	Q4_K:    {"Q4_K", QK_K, 144},
	Q5_K:    {"Q5_K", QK_K, 176},
	Q6_K:    {"Q6_K", QK_K, 210},
	Q8_K:    {"Q8_K", QK_K, 292},
	IQ2_XXS: {"IQ2_XXS", QK_K, 66},
	IQ2_XS:  {"IQ2_XS", QK_K, 74},
	IQ3_XXS: {"IQ3_XXS", QK_K, 98},
	IQ1_S:   {"IQ1_S", QK_K, 50},
	IQ4_NL:  {"IQ4_NL", 32, 18},
	IQ3_S:   {"IQ3_S", QK_K, 110},
	IQ2_S:   {"IQ2_S", QK_K, 82},
	IQ4_XS:  {"IQ4_XS", QK_K, 136},
	I8:      {"I8", 1, 1},
	I16:     {"I16", 1, 2},
	I32:     {"I32", 1, 4},
	I64:     {"I64", 1, 8},
	F64:     {"F64", 1, 8},
	IQ1_M:   {"IQ1_M", QK_K, 56},
	BF16:    {"BF16", 1, 2},
	TQ1_0:   {"TQ1_0", QK_K, 54},
	TQ2_0:   {"TQ2_0", QK_K, 66},
	MXFP4:   {"MXFP4", 32, 17},
	NVFP4:   {"NVFP4", 64, 36},
	Q1_0:    {"Q1_0", 128, 18},
	Q2_0:    {"Q2_0", 64, 18},
	F8_E4M3: {"F8_E4M3", 1, 1},
}

// String returns the ggml name of the type ("Q4_K", "IQ2_XXS", ...).
func (t Type) String() string {
	if ti, ok := typeInfos[t]; ok {
		return ti.name
	}
	return fmt.Sprintf("Type(%d)", uint32(t))
}

// Known reports whether t is a type id this package knows the layout of.
func (t Type) Known() bool { _, ok := typeInfos[t]; return ok }

// BlockSize returns the number of elements per block of t (0 if unknown).
func BlockSize(t Type) int { return typeInfos[t].blockSize }

// TypeSize returns the number of bytes per block of t (0 if unknown).
func TypeSize(t Type) int { return typeInfos[t].typeSize }

// RowBytes returns the number of bytes of a row of n elements of type t.
// n must be a multiple of BlockSize(t); it panics otherwise.
func RowBytes(t Type, n int) int {
	ti, ok := typeInfos[t]
	if !ok {
		panic(fmt.Sprintf("quant: unknown type %v", t))
	}
	if n%ti.blockSize != 0 {
		panic(fmt.Sprintf("quant: row of %d elements is not a multiple of %v block size %d", n, t, ti.blockSize))
	}
	return n / ti.blockSize * ti.typeSize
}

// Supported reports whether DequantRow, Dot and MatVec implement t.
func Supported(t Type) bool {
	switch t {
	case F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
		IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS:
		return true
	}
	return false
}
