package quant

import (
	"encoding/binary"
	"fmt"
)

// GridTable returns the lookup grid of an i-quant type as little-endian bytes, the layout the
// GPU kernels read: 8 bytes per entry for the iq2 types, 4 bytes per entry for IQ3_XXS.
func GridTable(t Type) []byte {
	var out []byte
	put64 := func(v []uint64) {
		out = make([]byte, 8*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint64(out[8*i:], x)
		}
	}
	switch t {
	case IQ2_XXS:
		put64(iq2xxs_grid[:])
	case IQ2_XS:
		put64(iq2xs_grid[:])
	case IQ2_S:
		put64(iq2s_grid[:])
	case IQ3_XXS:
		out = make([]byte, 4*len(iq3xxs_grid))
		for i, x := range iq3xxs_grid {
			binary.LittleEndian.PutUint32(out[4*i:], x)
		}
	default:
		panic(fmt.Sprintf("quant: no grid table for %v", t))
	}
	return out
}

// KSigns returns the 128-entry sign table shared by the iq2/iq3 types.
func KSigns() []byte { return append([]byte(nil), ksigns_iq2xs[:]...) }
