package gliner

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

// Tokenizer is the SentencePiece Unigram tokenizer of DeBERTa-v3, read from a Hugging Face
// tokenizer.json: normaliser (collapse whitespace, NFC, strip right), Metaspace
// pre-tokenizer ("▁" prepended to every word) and a Viterbi search over the piece scores.
type Tokenizer struct {
	pieces  map[string]int32 // piece -> id
	scores  []float64
	maxLen  int // longest piece, in bytes
	unkID   int32
	unkCost float64
	added   map[string]int32 // special tokens matched as whole words, e.g. <<ENT>>
}

type tokJSON struct {
	AddedTokens []struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
	Model struct {
		Type        string               `json:"type"`
		UnkID       int32                `json:"unk_id"`
		Vocab       [][2]json.RawMessage `json:"vocab"`
		ByteFallbac bool                 `json:"byte_fallback"`
	} `json:"model"`
}

// LoadTokenizer reads a Unigram tokenizer.json.
func LoadTokenizer(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var j tokJSON
	if err := json.Unmarshal(data, &j); err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	if j.Model.Type != "Unigram" {
		return nil, fmt.Errorf("tokenizer: model type %q, want Unigram", j.Model.Type)
	}
	t := &Tokenizer{pieces: make(map[string]int32, len(j.Model.Vocab)), unkID: j.Model.UnkID, added: map[string]int32{}}
	t.scores = make([]float64, len(j.Model.Vocab))
	minScore := math.Inf(1)
	for i, e := range j.Model.Vocab {
		var p string
		var s float64
		if err := json.Unmarshal(e[0], &p); err != nil {
			return nil, err
		}
		if err := json.Unmarshal(e[1], &s); err != nil {
			return nil, err
		}
		if _, dup := t.pieces[p]; !dup {
			t.pieces[p] = int32(i)
		}
		t.scores[i] = s
		minScore = math.Min(minScore, s)
		t.maxLen = max(t.maxLen, len(p))
	}
	// Hugging Face tokenizers: unknown pieces score min_score - 10.
	t.unkCost = minScore - 10
	for _, a := range j.AddedTokens {
		t.added[a.Content] = a.ID
	}
	return t, nil
}

// ID returns the id of an added (special) token, or -1.
func (t *Tokenizer) ID(tok string) int32 {
	if id, ok := t.added[tok]; ok {
		return id
	}
	if id, ok := t.pieces[tok]; ok {
		return id
	}
	return -1
}

// EncodeWord tokenizes one pre-split word the way `is_split_into_words=True` does.
func (t *Tokenizer) EncodeWord(word string, dst []int32) []int32 {
	if id, ok := t.added[word]; ok {
		return append(dst, id)
	}
	w := normalize(word)
	if w == "" {
		return dst
	}
	// Metaspace with prepend_scheme "always" and split: every space-separated part gets "▁".
	for _, part := range strings.Split(w, " ") {
		if part == "" {
			continue
		}
		dst = t.viterbi("▁"+part, dst)
	}
	return dst
}

// normalize applies the DeBERTa-v3 normaliser: runs of whitespace (2+) and \n\r\t become
// one space, then NFC, then right strip.
func normalize(s string) string {
	var b strings.Builder
	runes := []rune(s)
	for i := 0; i < len(runes); {
		r := runes[i]
		if r == '\n' || r == '\r' || r == '\t' {
			b.WriteByte(' ')
			i++
			continue
		}
		if unicode.IsSpace(r) {
			j := i
			for j < len(runes) && unicode.IsSpace(runes[j]) {
				j++
			}
			if j-i >= 2 {
				b.WriteByte(' ')
			} else {
				b.WriteRune(r)
			}
			i = j
			continue
		}
		b.WriteRune(r)
		i++
	}
	out := norm.NFC.String(b.String())
	return strings.TrimRightFunc(out, unicode.IsSpace)
}

// viterbi finds the highest-scoring segmentation of s into pieces (unknown characters
// become one unk token each, with consecutive unks fused, as in Hugging Face tokenizers).
func (t *Tokenizer) viterbi(s string, dst []int32) []int32 {
	n := len(s)
	best := make([]float64, n+1)
	from := make([]int, n+1)
	id := make([]int32, n+1)
	for i := 1; i <= n; i++ {
		best[i] = math.Inf(-1)
	}
	for i := 0; i < n; i++ {
		if math.IsInf(best[i], -1) || (i > 0 && !utf8.RuneStart(s[i])) {
			continue
		}
		_, rl := utf8.DecodeRuneInString(s[i:])
		matched := false
		for l := 1; l <= t.maxLen && i+l <= n; l++ {
			if i+l < n && !utf8.RuneStart(s[i+l]) {
				continue
			}
			if p, ok := t.pieces[s[i:i+l]]; ok {
				if l == rl {
					matched = true
				}
				if v := best[i] + t.scores[p]; v > best[i+l] {
					best[i+l], from[i+l], id[i+l] = v, i, p
				}
			}
		}
		if !matched { // no single-character piece: allow an unknown token for this rune
			if v := best[i] + t.unkCost; v > best[i+rl] {
				best[i+rl], from[i+rl], id[i+rl] = v, i, t.unkID
			}
		}
	}
	var rev []int32
	for i := n; i > 0; i = from[i] {
		if id[i] == t.unkID && len(rev) > 0 && rev[len(rev)-1] == t.unkID {
			continue // fuse consecutive unknowns
		}
		rev = append(rev, id[i])
	}
	for i := len(rev) - 1; i >= 0; i-- {
		dst = append(dst, rev[i])
	}
	return dst
}

// Word is a piece of the input text with its byte offsets.
type Word struct {
	Text       string
	Start, End int
}

// SplitWords splits text like GLiNER's whitespace splitter, the regex \w+(?:[-_]\w+)*|\S
// with Python's Unicode \w (letters, numbers and underscore).
func SplitWords(text string) []Word {
	var out []Word
	isW := func(r rune) bool { return r == '_' || unicode.IsLetter(r) || unicode.IsNumber(r) }
	i := 0
	for i < len(text) {
		r, sz := utf8.DecodeRuneInString(text[i:])
		if unicode.IsSpace(r) {
			i += sz
			continue
		}
		if !isW(r) {
			out = append(out, Word{text[i : i+sz], i, i + sz})
			i += sz
			continue
		}
		j := i
		for j < len(text) { // \w+
			r, sz := utf8.DecodeRuneInString(text[j:])
			if !isW(r) {
				break
			}
			j += sz
		}
		for j < len(text) { // (?:[-_]\w+)*
			if text[j] != '-' && text[j] != '_' {
				break
			}
			k := j + 1
			for k < len(text) {
				r, sz := utf8.DecodeRuneInString(text[k:])
				if !isW(r) {
					break
				}
				k += sz
			}
			if k == j+1 {
				break
			}
			j = k
		}
		out = append(out, Word{text[i:j], i, j})
		i = j
	}
	return out
}
