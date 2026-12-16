package main

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

const tinyTokenizer = `{
  "added_tokens": [{"id": 9, "content": "<|eot_id|>"}],
  "model": {"vocab": {
    "Hello": 0, "Ġworld": 1, "Ġ!": 2, "Ċ": 3, "Ġhow": 4, "Ġare": 5, "Ġyou": 6, "Ġ?": 7, "old": 9
  }}
}`

func loadTiny(t *testing.T) *Tokenizer {
	t.Helper()
	p := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(p, []byte(tinyTokenizer), 0o644); err != nil {
		t.Fatal(err)
	}
	tk, err := LoadTokenizer(p)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

func TestTokenizerEncode(t *testing.T) {
	tk := loadTiny(t)
	got := tk.Encode("Hello world! how are you?")
	want := []int{0, 1, 2, 4, 5, 6, 7}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Encode = %v, want %v", got, want)
	}
	if got := tk.Encode("Hello\nworld"); !reflect.DeepEqual(got, []int{0, 3, 1}) {
		t.Fatalf("newline Encode = %v", got)
	}
}

func TestTokenizerDecode(t *testing.T) {
	tk := loadTiny(t)
	if got := tk.Decode([]int{0, 1, 2, 3, 4}); got != "Hello world !\n how" {
		t.Fatalf("Decode = %q", got)
	}
	if got := tk.Decode([]int{12345}); got != "<UNK:12345>" {
		t.Fatalf("unknown id Decode = %q", got)
	}
}

func TestAddedTokensOverrideVocab(t *testing.T) {
	tk := loadTiny(t)
	if got := tk.Decode([]int{9}); got != "<|eot_id|>" {
		t.Fatalf("id 9 = %q, want the added special token", got)
	}
}

func TestLoadTokenizerErrors(t *testing.T) {
	if _, err := LoadTokenizer(filepath.Join(t.TempDir(), "nope.json")); err == nil {
		t.Fatal("expected error for missing file")
	}
	bad := filepath.Join(t.TempDir(), "bad.json")
	os.WriteFile(bad, []byte("{not json"), 0o644)
	if _, err := LoadTokenizer(bad); err == nil {
		t.Fatal("expected error for bad JSON")
	}
}
