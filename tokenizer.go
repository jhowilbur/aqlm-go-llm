package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type Tokenizer struct {
	IdToToken map[int]string
}

// Minimal structure to parse tokenizer.json
type TokenizerFile struct {
	Model struct {
		Vocab map[string]int `json:"vocab"`
	} `json:"model"`
	AddedTokens []struct {
		Id      int    `json:"id"`
		Content string `json:"content"`
	} `json:"added_tokens"`
}

func LoadTokenizer(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var tf TokenizerFile
	if err := json.Unmarshal(data, &tf); err != nil {
		return nil, err
	}

	idToToken := make(map[int]string)

	// 1. Load Vocab
	for token, id := range tf.Model.Vocab {
		idToToken[id] = token
	}

	// 2. Load Added Tokens (Special tokens can override)
	for _, at := range tf.AddedTokens {
		idToToken[at.Id] = at.Content
	}

	return &Tokenizer{IdToToken: idToToken}, nil
}

func (t *Tokenizer) Encode(text string) []int {
	// Very simple whitespace tokenizer for demo purposes
	// Llama 3 uses Tiktoken BPE, which is complex.
	// We will just try to match whole words or add spaces.
	// "The capital of France is" -> "The", " capital", " of", " France", " is"

	// Simple punctuation splitting
	text = strings.ReplaceAll(text, "\n", " <NEWLINE_TOKEN> ")
	for _, p := range []string{".", ",", "?", "!", ":", ";", "'", "\"", "(", ")", "[", "]"} {
		text = strings.ReplaceAll(text, p, " "+p+" ")
	}

	words := strings.Fields(text)
	var ids []int

	// Create reverse map (Token -> ID)
	tokenToId := make(map[string]int)
	for id, tok := range t.IdToToken {
		tokenToId[tok] = id
	}

	for i, word := range words {
		// Handle Newline marker
		if word == "<NEWLINE_TOKEN>" {
			// Llama 3/HuggingFace often uses "Ċ" (U+010A) for indent/newline, or raw "\n".
			// We'll try to find "Ċ" or "<0x0A>" or just use a known ID if possible.
			// Let's try looking up "Ċ".
			if id, ok := tokenToId["Ċ"]; ok {
				ids = append(ids, id)
				continue
			}
			if id, ok := tokenToId["\n"]; ok {
				ids = append(ids, id)
				continue
			}
			// Fallback to literal "\n" (raw bytes) if vocab supports it
			fmt.Println("Warning: Newline token not found in vocab")
			continue
		}

		// Try adding space prefix for non-first words (common in Llama tokenizer)
		prefix := ""
		if i > 0 {
			prefix = "Ġ" // Llama 3 often uses this or just space " " depending on json
			// Let's try both " " and "Ġ"
		}

		// Try raw word
		search := prefix + word

		if id, ok := tokenToId[search]; ok {
			ids = append(ids, id)
			continue
		}

		// Try with "Ġ" if we used " " or vice versa
		if prefix == "" {
			if id, ok := tokenToId["Ġ"+word]; ok {
				ids = append(ids, id)
				continue
			}
		} else {
			if id, ok := tokenToId[" "+word]; ok {
				ids = append(ids, id)
				continue
			}
		}

		// Fallback: regular word
		if id, ok := tokenToId[word]; ok {
			ids = append(ids, id)
			continue
		}

		fmt.Printf("Warning: Token not found for '%s'\n", word)
	}
	return ids
}

func (t *Tokenizer) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		if val, ok := t.IdToToken[id]; ok {
			// fmt.Printf("TOKEN: %d -> '%s'\n", id, val)
			sb.WriteString(convertToken(val))
		} else {
			// fmt.Printf("DEBUG: Token ID %d not found in vocab!\n", id)
			sb.WriteString(fmt.Sprintf("<UNK:%d>", id))
		}
	}
	return sb.String()
}

func convertToken(s string) string {
	// Simple replacement for common HuggingFace/Llama tokenizer artifacts
	// This might need refinement for exact Llama 3 decoding
	s = strings.ReplaceAll(s, "Ġ", " ")
	s = strings.ReplaceAll(s, "Ċ", "\n") // Newline often represented as Ċ in some BPE
	return s
}
