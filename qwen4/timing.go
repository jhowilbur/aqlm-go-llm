package qwen4

import (
	"fmt"
	"strings"
	"time"
)

// Timing, when non-nil, accumulates wall time per part of Forward (for profiling; not safe for
// concurrent Forward calls).
var Timing *Timers

// Timers holds accumulated wall times.
type Timers struct {
	HCMix, Attn, LinAttn, FFN, Head, PLE time.Duration
	Router, MoECPU                       time.Duration
	Tokens                               int
}

func (t *Timers) String() string {
	if t.Tokens == 0 {
		return "no tokens"
	}
	per := func(d time.Duration) string {
		return fmt.Sprintf("%.2fms", float64(d.Microseconds())/1000/float64(t.Tokens))
	}
	var b strings.Builder
	fmt.Fprintf(&b, "per token: hcmix %s, full-attn %s, lin-attn %s, ffn %s (router %s, cpu experts %s), head %s, ple %s",
		per(t.HCMix), per(t.Attn), per(t.LinAttn), per(t.FFN), per(t.Router), per(t.MoECPU), per(t.Head), per(t.PLE))
	return b.String()
}

// tick adds the time since *last to *d and resets *last (no-op when Timing is nil).
func tick(d *time.Duration, last *time.Time) {
	if Timing == nil {
		return
	}
	now := time.Now()
	*d += now.Sub(*last)
	*last = now
}
