package quant

import (
	"encoding/binary"
	"math"
)

// f16Table maps every fp16 bit pattern to its float32 value (256 KiB).
var f16Table [1 << 16]float32

func init() {
	for i := range f16Table {
		f16Table[i] = fp16ToF32Slow(uint16(i))
	}
}

// FP16ToF32 converts an IEEE 754 half-precision value to float32 exactly.
func FP16ToF32(h uint16) float32 { return f16Table[h] }

func fp16ToF32Slow(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal: mant * 2^-24
		f := float32(mant) * (1.0 / (1 << 24))
		return math.Float32frombits(math.Float32bits(f) | sign)
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// BF16ToF32 converts a bfloat16 value to float32 exactly.
func BF16ToF32(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

func le16(b []byte) uint16 { return binary.LittleEndian.Uint16(b) }
func le32(b []byte) uint32 { return binary.LittleEndian.Uint32(b) }

// halfAt reads the little-endian fp16 at b[0:2] as float32.
func halfAt(b []byte) float32 { return FP16ToF32(binary.LittleEndian.Uint16(b)) }
