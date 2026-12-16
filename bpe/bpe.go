// Package bpe is a pure-Go byte-level BPE tokenizer that reproduces
// llama.cpp's tokenizer (b13171) for GGUF vocabularies with
// tokenizer.ggml.model = "gpt2" and tokenizer.ggml.pre = "qwen4" / "qwen35"
// (Qwen3.5 and Qwen4 models).
//
// Encode output is bit-identical to llama_tokenize with add_special=false:
// special-token partitioning, the Qwen3.5 pre-tokenizer, the GPT-2
// byte-to-unicode mapping, ignore_merges and merge-rank BPE.
package bpe

import (
	"container/heap"
	"errors"
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

// GGUF tokenizer.ggml.token_type values.
const (
	TypeUndefined   int32 = 0
	TypeNormal      int32 = 1
	TypeUnknown     int32 = 2
	TypeControl     int32 = 3
	TypeUserDefined int32 = 4
	TypeUnused      int32 = 5
	TypeByte        int32 = 6
)

// Default GGUF special ids of Qwen4-35B-A3B.
const (
	DefaultEOS = 248046 // tokenizer.ggml.eos_token_id
	DefaultPad = 248044 // tokenizer.ggml.padding_token_id
)

// eogTexts are the token texts llama.cpp always treats as end-of-generation
// (llama-vocab.cpp, load: "control-looking token" list) that can occur in
// this family of vocabularies.
var eogTexts = []string{"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"}

// Tokenizer is safe for concurrent use after construction.
type Tokenizer struct {
	tokens []string // GGUF token text (byte-level encoded for normal tokens)
	types  []int32
	pre    string

	// raw byte string -> token id, for every token whose text is fully inside
	// the GPT-2 byte alphabet (equivalent to llama.cpp's text_to_token on the
	// byte-encoded word, since the encoding is a bijection).
	rawToID map[string]int32
	// byteToken[b] is the token for the single raw byte b (-1 if missing).
	byteToken [256]int32

	// BPE over interned symbols: ids < len(tokens) are tokens, larger ids are
	// merge results that are not in the vocabulary.
	symStr []string // raw bytes of every interned symbol
	merges map[uint64]mergeInfo

	ignoreMerges bool

	special []int32 // control/user-defined/unknown tokens, longest text first
	pieces  []string

	eog map[int]bool
}

type mergeInfo struct {
	rank   int32
	result int32
}

// byteEncoder maps a raw byte to its GPT-2 unicode character; byteDecoder is
// the inverse (code point -> byte, -1 when not in the alphabet).
var (
	byteEncoder [256]rune
	byteDecoder = map[rune]byte{}
)

func init() {
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			byteEncoder[b] = rune(b)
		} else {
			byteEncoder[b] = rune(256 + n)
			n++
		}
		byteDecoder[byteEncoder[b]] = byte(b)
	}
}

// decodeByteLevel turns a byte-level token text back into raw bytes. ok is
// false when the text contains characters outside the 256-char alphabet.
func decodeByteLevel(s string) (raw string, ok bool) {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		c, in := byteDecoder[r]
		if !in {
			return "", false
		}
		b.WriteByte(c)
	}
	return b.String(), true
}

// EncodeByteLevel maps raw bytes to the GPT-2 byte-level unicode form used
// by GGUF token texts and merges (exported for tools and tests).
func EncodeByteLevel(raw string) string {
	var b strings.Builder
	b.Grow(len(raw) * 2)
	for i := 0; i < len(raw); i++ {
		b.WriteRune(byteEncoder[raw[i]])
	}
	return b.String()
}

// New builds a tokenizer from the GGUF keys tokenizer.ggml.tokens,
// tokenizer.ggml.token_type, tokenizer.ggml.merges and tokenizer.ggml.pre.
// tokenTypes may be nil (all normal).
func New(tokens []string, tokenTypes []int32, merges []string, pre string) (*Tokenizer, error) {
	switch pre {
	case "qwen4", "qwen35":
	default:
		return nil, fmt.Errorf("bpe: unsupported tokenizer.ggml.pre %q (want qwen4 or qwen35)", pre)
	}
	if len(tokens) == 0 {
		return nil, errors.New("bpe: empty vocabulary")
	}
	if tokenTypes != nil && len(tokenTypes) != len(tokens) {
		return nil, fmt.Errorf("bpe: %d token types for %d tokens", len(tokenTypes), len(tokens))
	}
	t := &Tokenizer{
		tokens:       tokens,
		types:        make([]int32, len(tokens)),
		pre:          pre,
		rawToID:      make(map[string]int32, len(tokens)),
		ignoreMerges: pre == "qwen4", // llama-vocab.cpp: qwen4 sets ignore_merges, qwen35 does not
		eog:          map[int]bool{},
	}
	for i := range t.types {
		t.types[i] = TypeNormal
		if tokenTypes != nil {
			t.types[i] = tokenTypes[i]
		}
	}
	for i := range t.byteToken {
		t.byteToken[i] = -1
	}

	t.symStr = make([]string, len(tokens), len(tokens)+1024)
	t.pieces = make([]string, len(tokens))
	textToID := make(map[string]int32, len(tokens))
	for i, s := range tokens {
		textToID[s] = int32(i)
		raw, ok := decodeByteLevel(s)
		if ok {
			if _, dup := t.rawToID[raw]; !dup {
				t.rawToID[raw] = int32(i)
			}
			t.symStr[i] = raw
			if len(raw) == 1 && t.byteToken[raw[0]] < 0 {
				t.byteToken[raw[0]] = int32(i)
			}
		} else {
			t.symStr[i] = "\x00<non-byte-level>" + s // never produced by BPE
		}
		switch t.types[i] {
		case TypeNormal, TypeUndefined, TypeByte, TypeUnused:
			if ok {
				t.pieces[i] = raw
			} else {
				t.pieces[i] = s
			}
		default:
			t.pieces[i] = s
		}
	}

	// llama.cpp forces CONTROL on end-of-generation-looking tokens and marks
	// them EOG.
	for _, txt := range eogTexts {
		if id, ok := textToID[txt]; ok {
			if t.types[id] != TypeControl {
				t.types[id] = TypeControl
				t.pieces[id] = txt
			}
			t.eog[int(id)] = true
		}
	}
	if DefaultEOS < len(tokens) {
		t.eog[DefaultEOS] = true
	}

	// Merge ranks. Symbols are interned so that every merge is an id pair.
	extra := map[string]int32{}
	intern := func(encoded string) (int32, error) {
		if id, ok := textToID[encoded]; ok {
			return id, nil
		}
		if id, ok := extra[encoded]; ok {
			return id, nil
		}
		raw, ok := decodeByteLevel(encoded)
		if !ok {
			return -1, fmt.Errorf("bpe: merge part %q is not byte-level text", encoded)
		}
		id := int32(len(t.symStr))
		t.symStr = append(t.symStr, raw)
		extra[encoded] = id
		return id, nil
	}
	t.merges = make(map[uint64]mergeInfo, len(merges))
	for rank, m := range merges {
		// llama.cpp: split at the first space after position 0.
		sp := strings.IndexByte(m[min(1, len(m)):], ' ')
		if sp < 0 {
			return nil, fmt.Errorf("bpe: merge %d %q has no space", rank, m)
		}
		sp += min(1, len(m))
		a, b := m[:sp], m[sp+1:]
		ia, err := intern(a)
		if err != nil {
			return nil, err
		}
		ib, err := intern(b)
		if err != nil {
			return nil, err
		}
		ir, err := intern(a + b)
		if err != nil {
			return nil, err
		}
		key := uint64(uint32(ia))<<32 | uint64(uint32(ib))
		if _, dup := t.merges[key]; !dup { // llama.cpp keeps the first rank
			t.merges[key] = mergeInfo{rank: int32(rank), result: ir}
		}
	}

	for i, ty := range t.types {
		if ty == TypeControl || ty == TypeUserDefined || ty == TypeUnknown {
			if tokens[i] != "" {
				t.special = append(t.special, int32(i))
			}
		}
	}
	sort.SliceStable(t.special, func(a, b int) bool {
		return len(tokens[t.special[a]]) > len(tokens[t.special[b]])
	})
	return t, nil
}

// VocabSize returns the number of tokens.
func (t *Tokenizer) VocabSize() int { return len(t.tokens) }

// TokenType returns the (llama.cpp-adjusted) token type of id.
func (t *Tokenizer) TokenType(id int) int32 {
	if id < 0 || id >= len(t.types) {
		return TypeUndefined
	}
	return t.types[id]
}

// TokenID returns the id of a token by its exact GGUF text.
func (t *Tokenizer) TokenID(text string) (int, bool) {
	for _, id := range t.special {
		if t.tokens[id] == text {
			return int(id), true
		}
	}
	if raw, ok := decodeByteLevel(text); ok {
		if id, ok := t.rawToID[raw]; ok {
			return int(id), true
		}
	}
	for i, s := range t.tokens {
		if s == text {
			return i, true
		}
	}
	return 0, false
}

// SetEOG replaces the set of end-of-generation ids.
func (t *Tokenizer) SetEOG(ids ...int) {
	m := make(map[int]bool, len(ids))
	for _, id := range ids {
		m[id] = true
	}
	t.eog = m
}

// AddEOG adds ids to the end-of-generation set.
func (t *Tokenizer) AddEOG(ids ...int) {
	m := make(map[int]bool, len(t.eog)+len(ids))
	for k := range t.eog {
		m[k] = true
	}
	for _, id := range ids {
		m[id] = true
	}
	t.eog = m
}

// IsEOG reports whether id ends generation. By default this is llama.cpp's
// set: the GGUF eos (248046) plus <|im_end|> and <|endoftext|>.
func (t *Tokenizer) IsEOG(id int) bool { return t.eog[id] }

// EOGIDs returns the end-of-generation ids in ascending order.
func (t *Tokenizer) EOGIDs() []int {
	out := make([]int, 0, len(t.eog))
	for id := range t.eog {
		out = append(out, id)
	}
	sort.Ints(out)
	return out
}

// TokenString returns the text of a token: the decoded bytes for normal
// tokens (possibly an incomplete UTF-8 sequence) and the literal text for
// special tokens.
func (t *Tokenizer) TokenString(id int) string {
	if id < 0 || id >= len(t.pieces) {
		return ""
	}
	return t.pieces[id]
}

// Decode concatenates TokenString of every id.
func (t *Tokenizer) Decode(ids []int) string {
	n := 0
	for _, id := range ids {
		if id >= 0 && id < len(t.pieces) {
			n += len(t.pieces[id])
		}
	}
	var b strings.Builder
	b.Grow(n)
	for _, id := range ids {
		if id >= 0 && id < len(t.pieces) {
			b.WriteString(t.pieces[id])
		}
	}
	return b.String()
}

// fragment is a piece of input: raw text (tok < 0) or a special token.
type fragment struct {
	text string
	tok  int32
}

// Encode tokenizes text. With parseSpecial, control tokens (e.g.
// <|im_start|>, <|im_end|>) written in the text become their ids; user-defined
// tokens (e.g. <think>) are always matched, as in llama.cpp.
func (t *Tokenizer) Encode(text string, parseSpecial bool) []int {
	if text == "" {
		return []int{}
	}
	frags := []fragment{{text: text, tok: -1}}
	for _, sid := range t.special {
		ty := t.types[sid]
		if !parseSpecial && (ty == TypeControl || ty == TypeUnknown) {
			continue
		}
		st := t.tokens[sid]
		var out []fragment
		changed := false
		for fi, f := range frags {
			if f.tok >= 0 || !strings.Contains(f.text, st) {
				if changed {
					out = append(out, f)
				}
				continue
			}
			if !changed {
				changed = true
				out = make([]fragment, 0, len(frags)+4)
				out = append(out, frags[:fi]...)
			}
			s := f.text
			for {
				i := strings.Index(s, st)
				if i < 0 {
					if s != "" {
						out = append(out, fragment{text: s, tok: -1})
					}
					break
				}
				if i > 0 {
					out = append(out, fragment{text: s[:i], tok: -1})
				}
				out = append(out, fragment{tok: sid})
				s = s[i+len(st):]
			}
		}
		if changed {
			frags = out
		}
	}

	st := getState()
	defer putState(st)
	ids := make([]int, 0, len(text)/3+4)
	for _, f := range frags {
		if f.tok >= 0 {
			ids = append(ids, int(f.tok))
			continue
		}
		ids = t.encodeText(f.text, st, ids)
	}
	return ids
}

// encodeText runs pre-tokenization and BPE on text without special tokens.
func (t *Tokenizer) encodeText(text string, st *state, ids []int) []int {
	st.cpts = decodeRunes(text, st.cpts)
	if cap(st.flags) < len(st.cpts) {
		st.flags = make([]uint16, len(st.cpts))
	}
	st.flags = st.flags[:len(st.cpts)]
	for i, c := range st.cpts {
		st.flags[i] = cptFlags(c)
	}
	st.ends = splitQwen35(st.cpts, st.flags, st.ends[:0])

	start := 0
	for _, end := range st.ends {
		st.word = st.word[:0]
		for _, c := range st.cpts[start:end] {
			st.word = utf8.AppendRune(st.word, c)
		}
		start = end
		ids = t.encodeWord(st.word, st, ids)
	}
	return ids
}

// symbol is a node of the doubly linked list BPE works on.
type symbol struct {
	id         int32 // interned symbol id
	prev, next int32
	n          int32 // byte length (0 once merged away)
}

type bigram struct {
	left, right int32
	rank        int32
	size        int32
}

type bigramQueue []bigram

func (q bigramQueue) Len() int { return len(q) }
func (q bigramQueue) Less(i, j int) bool {
	if q[i].rank != q[j].rank {
		return q[i].rank < q[j].rank
	}
	return q[i].left < q[j].left
}
func (q bigramQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *bigramQueue) Push(x any)   { *q = append(*q, x.(bigram)) }
func (q *bigramQueue) Pop() (x any) { old := *q; x = old[len(old)-1]; *q = old[:len(old)-1]; return }

func (t *Tokenizer) addBigram(st *state, left, right int32) {
	if left < 0 || right < 0 {
		return
	}
	l, r := st.syms[left], st.syms[right]
	m, ok := t.merges[uint64(uint32(l.id))<<32|uint64(uint32(r.id))]
	if !ok {
		return
	}
	heap.Push(&st.queue, bigram{left: left, right: right, rank: m.rank, size: l.n + r.n})
}

// encodeWord applies BPE to one pre-token (raw bytes), mirroring
// llm_tokenizer_bpe_session::tokenize.
func (t *Tokenizer) encodeWord(word []byte, st *state, ids []int) []int {
	if t.ignoreMerges {
		if id, ok := t.rawToID[string(word)]; ok {
			return append(ids, int(id))
		}
	}
	if len(word) == 1 {
		if id := t.byteToken[word[0]]; id >= 0 {
			return append(ids, int(id))
		}
	}
	st.syms = st.syms[:0]
	for i, b := range word {
		next := int32(i + 1)
		if i == len(word)-1 {
			next = -1
		}
		st.syms = append(st.syms, symbol{id: t.byteToken[b], prev: int32(i - 1), next: next, n: 1})
	}
	st.queue = st.queue[:0]
	for i := 1; i < len(st.syms); i++ {
		t.addBigram(st, int32(i-1), int32(i))
	}
	for st.queue.Len() > 0 {
		bg := heap.Pop(&st.queue).(bigram)
		l, r := &st.syms[bg.left], &st.syms[bg.right]
		if l.n == 0 || r.n == 0 || l.n+r.n != bg.size {
			continue
		}
		l.id = t.merges[uint64(uint32(l.id))<<32|uint64(uint32(r.id))].result
		l.n += r.n
		r.n = 0
		l.next = r.next
		if r.next >= 0 {
			st.syms[r.next].prev = bg.left
		}
		t.addBigram(st, l.prev, bg.left)
		t.addBigram(st, bg.left, l.next)
	}
	off := 0
	for i := range st.syms {
		s := st.syms[i]
		if s.n == 0 {
			continue
		}
		if s.id >= 0 && int(s.id) < len(t.tokens) {
			ids = append(ids, int(s.id))
		} else {
			// not a token: fall back to one token per byte (llama.cpp
			// silently drops bytes without a token)
			for _, b := range word[off : off+int(s.n)] {
				if id := t.byteToken[b]; id >= 0 {
					ids = append(ids, int(id))
				}
			}
		}
		off += int(s.n)
	}
	return ids
}
