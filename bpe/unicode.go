package bpe

import (
	"sort"
	"sync"
)

// Code-point flags, bit-for-bit the same as llama.cpp's unicode_cpt_flags.
const (
	flagUndefined   = 0x0001
	flagNumber      = 0x0002 // \p{N}
	flagLetter      = 0x0004 // \p{L}
	flagSeparator   = 0x0008 // \p{Z}
	flagAccentMark  = 0x0010 // \p{M}
	flagPunctuation = 0x0020 // \p{P}
	flagSymbol      = 0x0040 // \p{S}
	flagControl     = 0x0080 // \p{C}
	flagWhitespace  = 0x0100 // \s
)

// bmpFlags is a flat lookup table for the Basic Multilingual Plane, built on
// first use; code points above it use a binary search over the range table.
var (
	bmpOnce  sync.Once
	bmpFlags []uint16
	wsSet    map[uint32]bool
)

func initFlags() {
	wsSet = make(map[uint32]bool, len(unicodeWhitespace))
	for _, w := range unicodeWhitespace {
		wsSet[w] = true
	}
	bmpFlags = make([]uint16, 0x10000)
	for i := range unicodeRangeStarts {
		start := unicodeRangeStarts[i]
		if start >= 0x10000 {
			break
		}
		end := uint32(0x10000)
		if i+1 < len(unicodeRangeStarts) && unicodeRangeStarts[i+1] < end {
			end = unicodeRangeStarts[i+1]
		}
		for c := start; c < end; c++ {
			bmpFlags[c] = unicodeRangeFlags[i]
		}
	}
	for _, w := range unicodeWhitespace {
		if w < 0x10000 {
			bmpFlags[w] |= flagWhitespace
		}
	}
}

// cptFlags returns llama.cpp's flags for code point c.
func cptFlags(c rune) uint16 {
	bmpOnce.Do(initFlags)
	if c >= 0 && c < 0x10000 {
		return bmpFlags[c]
	}
	if c < 0 || c > 0x10FFFF {
		return flagUndefined
	}
	u := uint32(c)
	i := sort.Search(len(unicodeRangeStarts), func(i int) bool { return unicodeRangeStarts[i] > u }) - 1
	f := unicodeRangeFlags[i]
	if wsSet[u] {
		f |= flagWhitespace
	}
	return f
}

// toLowerASCII mirrors llama.cpp's unicode_tolower for the only comparison
// the pre-tokenizer needs it for: matching ASCII letters after an apostrophe.
func toLowerASCII(c rune) rune {
	if c >= 'A' && c <= 'Z' {
		return c + ('a' - 'A')
	}
	if l, ok := unicodeLowerToASCII[c]; ok {
		return l
	}
	return c
}
