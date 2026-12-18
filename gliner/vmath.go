package gliner

import "math"

// Float32 approximations of erf and exp, accurate to a few ulp, used instead of the
// float64 math package in the hot loops (GELU over every FFN activation, softmax over
// every attention score). The SIMD build vectorises the same formulas.

// Rational approximation of erf on [-4, 4] (Eigen's generic_fast_erf_float);
// max abs error 4.2e-7 against math.Erf.
const (
	erfA1  = -2.72614225801306e-10
	erfA3  = 2.77068142495902e-08
	erfA5  = -2.10102402082508e-06
	erfA7  = -5.69250639462346e-05
	erfA9  = -7.34990630326855e-04
	erfA11 = -2.95459980854025e-03
	erfA13 = -1.60960333262415e-02
	erfB0  = -1.45660718464996e-05
	erfB2  = -2.13374055278905e-04
	erfB4  = -1.68282697438203e-03
	erfB6  = -7.37332916720468e-03
	erfB8  = -1.42647390514189e-02
)

func erf32(x float32) float32 {
	x = min(max(x, -4), 4)
	x2 := x * x
	p := float32(erfA1)
	p = p*x2 + erfA3
	p = p*x2 + erfA5
	p = p*x2 + erfA7
	p = p*x2 + erfA9
	p = p*x2 + erfA11
	p = p*x2 + erfA13
	q := float32(erfB0)
	q = q*x2 + erfB2
	q = q*x2 + erfB4
	q = q*x2 + erfB6
	q = q*x2 + erfB8
	return x * p / q
}

// exp32 is Cephes' expf: e^x = 2^n · e^r with |r| <= ln2/2 and a degree-5 polynomial.
const (
	expHi = 88.3762626647949
	expLo = -87.3365447505531
	log2e = 1.44269504088896341
	ln2Hi = 0.693359375
	ln2Lo = -2.12194440e-4
	expP0 = 1.9875691500e-4
	expP1 = 1.3981999507e-3
	expP2 = 8.3334519073e-3
	expP3 = 4.1665795894e-2
	expP4 = 1.6666665459e-1
	expP5 = 5.0000001201e-1
)

func exp32(x float32) float32 {
	x = min(max(x, expLo), expHi)
	n := float32(math.RoundToEven(float64(x * log2e)))
	r := x - n*ln2Hi - n*ln2Lo
	p := float32(expP0)
	p = p*r + expP1
	p = p*r + expP2
	p = p*r + expP3
	p = p*r + expP4
	p = p*r + expP5
	y := p*r*r + r + 1
	return y * math.Float32frombits(uint32(int32(n)+127)<<23)
}

func geluGeneric(x []float32) {
	for i, v := range x {
		x[i] = 0.5 * v * (1 + erf32(v*math.Sqrt2/2))
	}
}

// expSubGeneric sets x[i] = exp(x[i]-m) and returns the sum.
func expSubGeneric(x []float32, m float32) float32 {
	var s float32
	for i, v := range x {
		e := exp32(v - m)
		x[i] = e
		s += e
	}
	return s
}
