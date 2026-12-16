package bpe

import "unicode/utf8"

// The Qwen3.5 / Qwen4 pre-tokenizer regex (tokenizer.json):
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// Go's regexp has no lookahead, so splitQwen35 is a line-by-line port of
// llama.cpp's unicode_regex_split_custom_qwen35 (src/unicode.cpp, b13171),
// including its quirks, so that word boundaries match llama.cpp exactly.

// decodeRunes converts text to code points the way llama.cpp's
// unicode_cpts_from_utf8 does: every invalid byte becomes U+FFFD.
func decodeRunes(text string, dst []rune) []rune {
	dst = dst[:0]
	for i := 0; i < len(text); {
		c := text[i]
		if c < utf8.RuneSelf {
			dst = append(dst, rune(c))
			i++
			continue
		}
		r, n := utf8.DecodeRuneInString(text[i:])
		dst = append(dst, r) // RuneError for invalid input, n == 1
		i += n
	}
	return dst
}

// splitQwen35 appends to ends the exclusive end index (in code points) of
// every pre-token of cpts, and returns it.
func splitQwen35(cpts []rune, flags []uint16, ends []int) []int {
	n := len(cpts)
	const outOfRange = -1
	getCpt := func(pos int) rune {
		if pos < n {
			return cpts[pos]
		}
		return outOfRange
	}
	getFlags := func(pos int) uint16 {
		if pos < n {
			return flags[pos]
		}
		return 0
	}
	const lm = flagLetter | flagAccentMark
	const notPunct = flagWhitespace | flagLetter | flagAccentMark | flagNumber

	for pos := 0; pos < n; {
		cpt := cpts[pos]
		fl := flags[pos]

		// (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if cpt == '\'' && pos+1 < n {
			next := toLowerASCII(cpts[pos+1])
			if next == 's' || next == 't' || next == 'm' || next == 'd' {
				pos += 2
				ends = append(ends, pos)
				continue
			}
			if pos+2 < n {
				nn := toLowerASCII(cpts[pos+2])
				if (next == 'r' && nn == 'e') || (next == 'v' && nn == 'e') || (next == 'l' && nn == 'l') {
					pos += 3
					ends = append(ends, pos)
					continue
				}
			}
		}

		// [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
		if !(cpt == '\r' || cpt == '\n' || fl&flagNumber != 0) {
			if fl&lm != 0 || getFlags(pos+1)&lm != 0 {
				pos++
				for getFlags(pos)&lm != 0 {
					pos++
				}
				ends = append(ends, pos)
				continue
			}
		}

		// \p{N}
		if fl&flagNumber != 0 {
			pos++
			ends = append(ends, pos)
			continue
		}

		// <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
		fl2 := fl
		if cpt == ' ' {
			fl2 = getFlags(pos + 1)
		}
		if fl2&notPunct == 0 && fl != 0 {
			if cpt == ' ' {
				pos++
			}
			for fl2&notPunct == 0 && fl2 != 0 {
				pos++
				fl2 = getFlags(pos)
			}
			for c := getCpt(pos); c == '\r' || c == '\n'; c = getCpt(pos) {
				pos++
			}
			ends = append(ends, pos)
			continue
		}

		numWS := 0
		lastEndRN := 0
		for getFlags(pos+numWS)&flagWhitespace != 0 {
			if c := cpts[pos+numWS]; c == '\r' || c == '\n' {
				lastEndRN = pos + numWS + 1
			}
			numWS++
		}

		// \s*[\r\n]+
		if lastEndRN > 0 {
			pos = lastEndRN
			ends = append(ends, pos)
			continue
		}

		// \s+(?!\S)
		if numWS > 1 && getCpt(pos+numWS) != outOfRange {
			pos += numWS - 1
			ends = append(ends, pos)
			continue
		}

		// \s+
		if numWS > 0 {
			pos += numWS
			ends = append(ends, pos)
			continue
		}

		// no match
		pos++
		ends = append(ends, pos)
	}
	return ends
}
