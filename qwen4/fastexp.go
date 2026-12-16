package qwen4

import "math"

// expf is a float32 exp accurate to about 2 ulp (Cephes-style: x = n*ln2 + r, |r| <= ln2/2,
// degree-6 polynomial for e^r, then scale by 2^n through the exponent bits). It is several
// times faster than float32(math.Exp(float64(x))), which matters for the hundreds of thousands
// of sigmoids per token.
func expf(x float32) float32 {
	if x > 88.37 {
		return float32(math.Inf(1))
	}
	if x < -87.33 {
		return 0
	}
	const log2e = 1.44269504088896341
	n := float32(math.Floor(float64(x*log2e + 0.5)))
	// two-constant Cody-Waite reduction keeps r exact enough in float32
	r := x - n*0.693359375
	r -= n * -2.12194440e-4
	p := float32(1.9875691500e-4)
	p = p*r + 1.3981999507e-3
	p = p*r + 8.3334519073e-3
	p = p*r + 4.1665795894e-2
	p = p*r + 1.6666665459e-1
	p = p*r + 5.0000001201e-1
	e := p*r*r + r + 1
	return e * math.Float32frombits(uint32(int32(n)+127)<<23)
}
