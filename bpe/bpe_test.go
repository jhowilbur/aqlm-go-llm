package bpe

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

type goldenCase struct {
	goldenInput
	// Bytes holds the input when it is not valid UTF-8 (JSON strings cannot).
	Bytes []byte `json:"bytes,omitempty"`
	IDs   []int  `json:"ids"`
}

const goldenFile = "testdata/golden.json"

// llamaTokenize runs llama.cpp's llama-tokenize (the oracle) on text.
func llamaTokenize(t *testing.T, bin, model, text string, parseSpecial bool) []int {
	t.Helper()
	f := filepath.Join(t.TempDir(), "in.txt")
	if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"-m", model, "-f", f, "--no-escape", "--ids", "--log-disable", "--no-bos"}
	if !parseSpecial {
		args = append(args, "--no-parse-special") // parsing special tokens is llama-tokenize's default
	}
	cmd := exec.Command(bin, args...)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Dir(bin))
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("llama-tokenize %q: %v\n%s", text, err, out)
	}
	line := strings.TrimSpace(string(out))
	if i := strings.LastIndex(line, "\n"); i >= 0 {
		line = line[i+1:]
	}
	var ids []int
	if err := json.Unmarshal([]byte(line), &ids); err != nil {
		t.Fatalf("parse %q: %v", line, err)
	}
	if ids == nil {
		ids = []int{}
	}
	return ids
}

// TestRegenerateGolden rebuilds testdata/golden.json from llama.cpp. Run with
//
//	BPE_REGEN_GOLDEN=/path/to/llama-tokenize go test ./bpe -run TestRegenerateGolden
func TestRegenerateGolden(t *testing.T) {
	bin := os.Getenv("BPE_REGEN_GOLDEN")
	if bin == "" {
		t.Skip("set BPE_REGEN_GOLDEN=<llama-tokenize binary> to regenerate")
	}
	var cases []goldenCase
	for _, in := range goldenInputs() {
		ids := llamaTokenize(t, bin, modelPath(), in.Text, in.ParseSpecial)
		c := goldenCase{goldenInput: in, IDs: ids}
		if !utf8.ValidString(in.Text) {
			c.Bytes = []byte(in.Text)
		}
		cases = append(cases, c)
	}
	b, err := json.MarshalIndent(cases, "", " ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goldenFile, append(b, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %d cases", len(cases))
}

func readGolden(t *testing.T) []goldenCase {
	t.Helper()
	b, err := os.ReadFile(goldenFile)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var cases []goldenCase
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	for i := range cases {
		if cases[i].Bytes != nil {
			cases[i].Text = string(cases[i].Bytes)
		}
	}
	return cases
}

func TestGolden(t *testing.T) {
	tok := loadTokenizer(t)
	cases := readGolden(t)

	// The golden inputs must still be the ones the test code generates
	// (catches a stale golden file after editing cases or ChatPrompt).
	want := map[string]goldenInput{}
	for _, in := range goldenInputs() {
		want[in.Name] = in
	}
	pass := 0
	for _, c := range cases {
		if w, ok := want[c.Name]; !ok || w != c.goldenInput {
			t.Errorf("%s: golden input is stale; regenerate golden.json", c.Name)
			continue
		}
		got := tok.Encode(c.Text, c.ParseSpecial)
		if !reflect.DeepEqual(got, c.IDs) {
			t.Errorf("%s: Encode(%q, %v)\n got %v\nwant %v", c.Name, c.Text, c.ParseSpecial, got, c.IDs)
			continue
		}
		pass++
	}
	if len(cases) != len(want) {
		t.Errorf("golden has %d cases, code defines %d", len(cases), len(want))
	}
	t.Logf("golden: %d/%d match llama.cpp", pass, len(cases))
}

func TestRoundTrip(t *testing.T) {
	tok := loadTokenizer(t)
	for _, c := range goldenInputs() {
		if !utf8.ValidString(c.Text) {
			continue // invalid bytes become U+FFFD, as in llama.cpp
		}
		for _, ps := range []bool{false, true} {
			if got := tok.Decode(tok.Encode(c.Text, ps)); got != c.Text {
				t.Errorf("%s (parseSpecial=%v): round trip\n got %q\nwant %q", c.Name, ps, got, c.Text)
			}
		}
	}
}

func TestChatTemplate(t *testing.T) {
	b, err := os.ReadFile("testdata/chat_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var want map[string]string // rendered with Jinja from chat_template.jinja
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	for _, c := range chatCases {
		got := ChatPrompt(c.Messages, c.AddGen, c.Thinking)
		w, ok := want[c.Name]
		if !ok {
			t.Errorf("%s: missing from chat_golden.json", c.Name)
			continue
		}
		if got != w {
			t.Errorf("%s:\n got %q\nwant %q", c.Name, got, w)
		}
	}
	if len(want) != len(chatCases) {
		t.Errorf("chat_golden.json has %d cases, code defines %d", len(want), len(chatCases))
	}
}

func TestSpecialTokens(t *testing.T) {
	tok := loadTokenizer(t)
	v := loadVocab(t)
	if tok.VocabSize() != 248320 || len(v.Merges) != 247587 || v.Pre != "qwen4" {
		t.Fatalf("unexpected vocab: %d tokens, %d merges, pre %q", tok.VocabSize(), len(v.Merges), v.Pre)
	}
	if v.EOS != DefaultEOS || v.Pad != DefaultPad {
		t.Errorf("GGUF eos/pad = %d/%d, constants %d/%d", v.EOS, v.Pad, DefaultEOS, DefaultPad)
	}
	for _, s := range []string{"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<|vision_start|>"} {
		id, ok := tok.TokenID(s)
		if !ok {
			t.Errorf("%s not in vocab", s)
			continue
		}
		if tok.TokenString(id) != s {
			t.Errorf("TokenString(%d) = %q, want %q", id, tok.TokenString(id), s)
		}
		t.Logf("%-18s id=%d type=%d eog=%v", s, id, tok.TokenType(id), tok.IsEOG(id))
	}
	t.Logf("eos=%d %q pad=%d %q eog=%v", DefaultEOS, tok.TokenString(DefaultEOS), DefaultPad, tok.TokenString(DefaultPad), tok.EOGIDs())
	imEnd, _ := tok.TokenID("<|im_end|>")
	if !tok.IsEOG(imEnd) || !tok.IsEOG(DefaultEOS) {
		t.Errorf("IsEOG: im_end=%v eos=%v", tok.IsEOG(imEnd), tok.IsEOG(DefaultEOS))
	}
	if tok.IsEOG(0) {
		t.Error("IsEOG(0)")
	}
}

func TestNewErrors(t *testing.T) {
	if _, err := New([]string{"a"}, nil, nil, "llama3"); err == nil {
		t.Error("want error for unsupported pre")
	}
	if _, err := New(nil, nil, nil, "qwen4"); err == nil {
		t.Error("want error for empty vocab")
	}
	if _, err := New([]string{"a", "b"}, []int32{1}, nil, "qwen4"); err == nil {
		t.Error("want error for type count mismatch")
	}
}

// TestTinyVocab checks BPE mechanics on a hand-made vocabulary.
func TestTinyVocab(t *testing.T) {
	var tokens []string
	for b := 0; b < 256; b++ {
		tokens = append(tokens, EncodeByteLevel(string([]byte{byte(b)})))
	}
	tokens = append(tokens, "ab", "abc", "Ġab", "<|im_end|>") // 256..259
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = TypeNormal
	}
	types[259] = TypeControl
	merges := []string{"a b", "ab c", "Ġ ab"}
	tok, err := New(tokens, types, merges, "qwen35")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		in   string
		ps   bool
		want []int
	}{
		{"abc", false, []int{257}},
		{"abcab", false, []int{257, 256}},
		{" ab", false, []int{258}},
		{"x<|im_end|>", true, []int{'x', 259}},
		{"x<|im_end|>", false, []int{'x', '<', '|', 'i', 'm', '_', 'e', 'n', 'd', '|', '>'}},
	}
	for _, c := range cases {
		if got := tok.Encode(c.in, c.ps); !reflect.DeepEqual(got, c.want) {
			t.Errorf("Encode(%q,%v) = %v, want %v", c.in, c.ps, got, c.want)
		}
	}
	if !tok.IsEOG(259) {
		t.Error("<|im_end|> should be EOG")
	}
}

func benchText() string {
	var b strings.Builder
	for _, c := range goldenInputs() {
		b.WriteString(c.Text)
		b.WriteString("\n")
	}
	s := b.String()
	for len(s) < 10*1024 {
		s += s
	}
	return s[:10*1024]
}

func BenchmarkEncode10KB(b *testing.B) {
	tok := loadTokenizer(b)
	text := benchText()
	n := len(tok.Encode(text, true))
	b.SetBytes(int64(len(text)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.Encode(text, true)
	}
	b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "tokens/s")
}

func BenchmarkDecode10KB(b *testing.B) {
	tok := loadTokenizer(b)
	ids := tok.Encode(benchText(), true)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.Decode(ids)
	}
	b.ReportMetric(float64(len(ids)*b.N)/b.Elapsed().Seconds(), "tokens/s")
}

func ExampleChatPrompt() {
	fmt.Printf("%q\n", ChatPrompt([]Message{{Role: "user", Content: "Hi"}}, true, false))
	// Output: "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
}

// TestDiffLlamaCpp compares Encode with llama.cpp on whole files and on
// generated random-Unicode text. Run with
//
//	BPE_REGEN_GOLDEN=/path/to/llama-tokenize BPE_DIFF_FILES=a.txt,b.go go test ./bpe -run TestDiffLlamaCpp
func TestDiffLlamaCpp(t *testing.T) {
	bin := os.Getenv("BPE_REGEN_GOLDEN")
	if bin == "" {
		t.Skip("set BPE_REGEN_GOLDEN=<llama-tokenize binary> (and optionally BPE_DIFF_FILES)")
	}
	tok := loadTokenizer(t)
	texts := map[string]string{"random_unicode": randomUnicode(20000)}
	for _, f := range strings.Split(os.Getenv("BPE_DIFF_FILES"), ",") {
		if f == "" {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		texts[f] = string(b)
	}
	for name, text := range texts {
		for _, ps := range []bool{true, false} {
			want := llamaTokenize(t, bin, modelPath(), text, ps)
			got := tok.Encode(text, ps)
			if reflect.DeepEqual(got, want) {
				t.Logf("%s (parseSpecial=%v): %d tokens identical", name, ps, len(got))
				continue
			}
			i := 0
			for i < len(got) && i < len(want) && got[i] == want[i] {
				i++
			}
			lo := max(0, i-5)
			t.Errorf("%s (parseSpecial=%v): first difference at token %d of %d/%d\n got %v %q\nwant %v %q",
				name, ps, i, len(got), len(want),
				got[lo:min(len(got), i+5)], tok.Decode(got[lo:min(len(got), i+5)]),
				want[lo:min(len(want), i+5)], tok.Decode(want[lo:min(len(want), i+5)]))
		}
	}
}

// randomUnicode builds deterministic text mixing ASCII, punctuation, digits,
// whitespace, accents, combining marks, CJK, emoji and rare scripts.
func randomUnicode(n int) string {
	pools := [][2]rune{
		{0x20, 0x7E}, {0x20, 0x7E}, {0x20, 0x7E}, {'0', '9'}, {0xA0, 0x17F}, {0x300, 0x36F},
		{0x370, 0x3FF}, {0x400, 0x4FF}, {0x590, 0x6FF}, {0x900, 0x97F}, {0xE00, 0xE7F},
		{0x2000, 0x206F}, {0x2100, 0x22FF}, {0x3000, 0x30FF}, {0x4E00, 0x4FFF}, {0xAC00, 0xAD00},
		{0xFE00, 0xFE0F}, {0xFF00, 0xFFEF}, {0x1F300, 0x1F6FF}, {0x1F900, 0x1F9FF}, {0x10000, 0x1007F},
		{0x1D400, 0x1D7FF}, {0xE0000, 0xE007F},
	}
	ws := []string{" ", "  ", "\n", "\t", "\r\n", " \n ", " ", "　", "'s", "'LL", "'"}
	var seed uint64 = 0x9E3779B97F4A7C15
	next := func() uint64 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed }
	var b strings.Builder
	for b.Len() < n {
		if next()%5 == 0 {
			b.WriteString(ws[next()%uint64(len(ws))])
			continue
		}
		p := pools[next()%uint64(len(pools))]
		for k := int(next()%6) + 1; k > 0; k-- {
			r := p[0] + rune(next()%uint64(p[1]-p[0]+1))
			if utf8.ValidRune(r) {
				b.WriteRune(r)
			}
		}
	}
	return b.String()
}
