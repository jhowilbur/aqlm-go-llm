package qwen4

import "testing"

func TestExpStatsVictim(t *testing.T) {
	s := newExpStats(8)
	expOf := []int16{0, 1, 2}
	// expert 0 used often, expert 1 once long ago, expert 2 once recently
	s.use([]int{1})
	for i := 0; i < 20; i++ {
		s.use([]int{0})
	}
	s.use([]int{2})
	if v := s.victim(expOf); v != 1 {
		t.Fatalf("victim = %d, want 1 (old and rare)", v)
	}
	// experts the current token uses are never evicted
	s.use([]int{1, 2})
	if v := s.victim(expOf); v != 0 {
		t.Fatalf("victim = %d, want 0 (the only one not in use)", v)
	}
	// an empty slot goes first
	if v := s.victim([]int16{0, -1, 2}); v != 1 {
		t.Fatalf("victim = %d, want the empty slot 1", v)
	}
	// a frequent expert outlives a rare one of the same age
	s2 := newExpStats(4)
	for i := 0; i < 50; i++ {
		s2.use([]int{0})
	}
	s2.use([]int{1})
	s2.use([]int{0})
	for i := 0; i < 10; i++ {
		s2.use([]int{3})
	}
	if v := s2.victim([]int16{0, 1}); v != 1 {
		t.Fatalf("victim = %d, want 1", v)
	}
}
