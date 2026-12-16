package bpe

import (
	"bufio"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// Test-only GGUF header reader: it reads the key/value section and stops
// before the tensor infos, so the multi-GB model file is never read whole.

const defaultModel = "../models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"

func modelPath() string {
	if p := os.Getenv("BPE_GGUF"); p != "" {
		return p
	}
	return defaultModel
}

type vocabFile struct {
	Tokens       []string `json:"tokens"`
	TokenTypes   []int32  `json:"token_types"`
	Merges       []string `json:"merges"`
	Pre          string   `json:"pre"`
	EOS          int      `json:"eos"`
	Pad          int      `json:"pad"`
	ChatTemplate string   `json:"chat_template"`
}

type ggufReader struct {
	r *bufio.Reader
}

func (g *ggufReader) u32() (uint32, error) {
	var b [4]byte
	_, err := io.ReadFull(g.r, b[:])
	return binary.LittleEndian.Uint32(b[:]), err
}

func (g *ggufReader) u64() (uint64, error) {
	var b [8]byte
	_, err := io.ReadFull(g.r, b[:])
	return binary.LittleEndian.Uint64(b[:]), err
}

func (g *ggufReader) str() (string, error) {
	n, err := g.u64()
	if err != nil {
		return "", err
	}
	if n > 1<<28 {
		return "", fmt.Errorf("gguf: string too long (%d)", n)
	}
	b := make([]byte, n)
	_, err = io.ReadFull(g.r, b)
	return string(b), err
}

var ggufScalarSize = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

// value reads a value of type typ. Scalars are returned as int64 (integers,
// bool) or skipped (floats -> nil); arrays of strings as []string, arrays of
// integers as []int64.
func (g *ggufReader) value(typ uint32) (any, error) {
	switch typ {
	case 8:
		return g.str()
	case 9:
		et, err := g.u32()
		if err != nil {
			return nil, err
		}
		n, err := g.u64()
		if err != nil {
			return nil, err
		}
		switch {
		case et == 8:
			out := make([]string, n)
			for i := range out {
				if out[i], err = g.str(); err != nil {
					return nil, err
				}
			}
			return out, nil
		case et == 9:
			for i := uint64(0); i < n; i++ {
				if _, err := g.value(9); err != nil {
					return nil, err
				}
			}
			return nil, nil
		default:
			size, ok := ggufScalarSize[et]
			if !ok {
				return nil, fmt.Errorf("gguf: bad array type %d", et)
			}
			buf := make([]byte, int(n)*size)
			if _, err := io.ReadFull(g.r, buf); err != nil {
				return nil, err
			}
			out := make([]int64, n)
			for i := range out {
				out[i] = readInt(buf[i*size:(i+1)*size], et)
			}
			return out, nil
		}
	default:
		size, ok := ggufScalarSize[typ]
		if !ok {
			return nil, fmt.Errorf("gguf: bad type %d", typ)
		}
		buf := make([]byte, size)
		if _, err := io.ReadFull(g.r, buf); err != nil {
			return nil, err
		}
		if typ == 6 || typ == 12 {
			return nil, nil
		}
		return readInt(buf, typ), nil
	}
}

func readInt(b []byte, typ uint32) int64 {
	switch typ {
	case 0, 7:
		return int64(b[0])
	case 1:
		return int64(int8(b[0]))
	case 2:
		return int64(binary.LittleEndian.Uint16(b))
	case 3:
		return int64(int16(binary.LittleEndian.Uint16(b)))
	case 4:
		return int64(binary.LittleEndian.Uint32(b))
	case 5:
		return int64(int32(binary.LittleEndian.Uint32(b)))
	default:
		return int64(binary.LittleEndian.Uint64(b))
	}
}

// readGGUFVocab extracts the tokenizer keys from a GGUF header.
func readGGUFVocab(path string) (*vocabFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	g := &ggufReader{r: bufio.NewReaderSize(f, 1<<20)}
	var magic [4]byte
	if _, err := io.ReadFull(g.r, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "GGUF" {
		return nil, errors.New("gguf: bad magic")
	}
	if v, err := g.u32(); err != nil || v < 2 {
		return nil, fmt.Errorf("gguf: unsupported version %d (%v)", v, err)
	}
	if _, err := g.u64(); err != nil { // n_tensors
		return nil, err
	}
	nkv, err := g.u64()
	if err != nil {
		return nil, err
	}
	v := &vocabFile{EOS: -1, Pad: -1}
	for i := uint64(0); i < nkv; i++ {
		key, err := g.str()
		if err != nil {
			return nil, err
		}
		typ, err := g.u32()
		if err != nil {
			return nil, err
		}
		val, err := g.value(typ)
		if err != nil {
			return nil, fmt.Errorf("gguf: key %s: %w", key, err)
		}
		switch key {
		case "tokenizer.ggml.tokens":
			v.Tokens = val.([]string)
		case "tokenizer.ggml.token_type":
			for _, x := range val.([]int64) {
				v.TokenTypes = append(v.TokenTypes, int32(x))
			}
		case "tokenizer.ggml.merges":
			v.Merges = val.([]string)
		case "tokenizer.ggml.pre":
			v.Pre = val.(string)
		case "tokenizer.ggml.eos_token_id":
			v.EOS = int(val.(int64))
		case "tokenizer.ggml.padding_token_id":
			v.Pad = int(val.(int64))
		case "tokenizer.chat_template":
			v.ChatTemplate = val.(string)
		}
	}
	if len(v.Tokens) == 0 || len(v.Merges) == 0 {
		return nil, errors.New("gguf: tokenizer keys missing")
	}
	return v, nil
}

const vocabCache = "testdata/vocab.json.gz"

func writeVocabCache(v *vocabFile) error {
	tmp := vocabCache + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	zw := gzip.NewWriter(f)
	if err := json.NewEncoder(zw).Encode(v); err != nil {
		f.Close()
		return err
	}
	if err := zw.Close(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, vocabCache)
}

func readVocabCache() (*vocabFile, error) {
	f, err := os.Open(vocabCache)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	var v vocabFile
	if err := json.NewDecoder(zr).Decode(&v); err != nil {
		return nil, err
	}
	return &v, nil
}

var (
	vocabOnce sync.Once
	vocabVal  *vocabFile
	vocabErr  error
	tokOnce   sync.Once
	tokVal    *Tokenizer
	tokErr    error
)

// loadVocab returns the vocabulary from testdata/vocab.json.gz, extracting it
// from the GGUF header first if the cache is missing; it skips the test when
// neither is available.
func loadVocab(tb testing.TB) *vocabFile {
	tb.Helper()
	vocabOnce.Do(func() {
		if v, err := readVocabCache(); err == nil {
			vocabVal = v
			return
		}
		v, err := readGGUFVocab(modelPath())
		if err != nil {
			vocabErr = err
			return
		}
		if err := os.MkdirAll(filepath.Dir(vocabCache), 0o755); err == nil {
			_ = writeVocabCache(v)
		}
		vocabVal = v
	})
	if vocabErr != nil {
		tb.Skipf("no vocabulary (%s missing and GGUF unreadable: %v)", vocabCache, vocabErr)
	}
	return vocabVal
}

func loadTokenizer(tb testing.TB) *Tokenizer {
	tb.Helper()
	v := loadVocab(tb)
	tokOnce.Do(func() { tokVal, tokErr = New(v.Tokens, v.TokenTypes, v.Merges, v.Pre) })
	if tokErr != nil {
		tb.Fatalf("New: %v", tokErr)
	}
	return tokVal
}
