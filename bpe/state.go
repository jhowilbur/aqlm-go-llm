package bpe

import "sync"

// state holds per-call scratch buffers, pooled to keep Encode allocation-light.
type state struct {
	cpts  []rune
	flags []uint16
	ends  []int
	word  []byte
	syms  []symbol
	queue bigramQueue
}

var statePool = sync.Pool{New: func() any { return new(state) }}

func getState() *state  { return statePool.Get().(*state) }
func putState(s *state) { statePool.Put(s) }
