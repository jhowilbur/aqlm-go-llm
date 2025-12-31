package main

import (
	"math"
)

// applyRoPE performs rotary positional embedding rotation on Q or K vectors
// Llama 3 specific scaling: Factor=32.0, Low=1.0, High=4.0, Original=8192
func applyRoPE(x []float32, pos int, headDim int) {
	// Llama 3 uses a base of 500,000
	const thetaBase = 500000.0
	const factor = 32.0
	const lowFreqFactor = 1.0
	const highFreqFactor = 4.0
	const originalMaxPos = 8192.0

	half := headDim / 2
	freqs := make([]float64, half)

	for i := 0; i < half; i++ {
		// Standard frequency
		freq := 1.0 / math.Pow(thetaBase, float64(2*i)/float64(headDim))

		// Llama 3 Scaling
		wavelen := 2 * math.Pi / freq

		if wavelen > originalMaxPos/lowFreqFactor {
			freq /= factor
		} else if wavelen > originalMaxPos/highFreqFactor {
			// Smooth interpolation
			smooth := (originalMaxPos/wavelen - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
			freq = (1.0-smooth)*(freq/factor) + smooth*freq
		}

		freqs[i] = freq
	}

	// We need to copy because we modify in place and need original values
	// Optimization: process in one pass if careful, but copy is safer for correctness first.
	// x_new[i]      = x[i]*cos - x[i+half]*sin
	// x_new[i+half] = x[i+half]*cos + x[i]*sin

	xCopy := make([]float32, half)
	copy(xCopy, x[:half]) // Store first half

	for i := 0; i < half; i++ {
		theta := freqs[i] * float64(pos)
		cos := float32(math.Cos(theta))
		sin := float32(math.Sin(theta))

		val1 := xCopy[i]  // Original x[i]
		val2 := x[i+half] // Original x[i+half]

		x[i] = val1*cos - val2*sin
		x[i+half] = val2*cos + val1*sin
	}
}

// DotProduct calculates dot product of two vectors
func DotProduct(a, b []float32) float32 {
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// Softmax applies softmax to a slice of float32
func Softmax(x []float32) {
	var maxVal float32 = -1e9
	for _, v := range x {
		if v > maxVal {
			maxVal = v
		}
	}

	var sum float32
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - maxVal)))
		sum += x[i]
	}

	invSum := 1.0 / sum
	for i := range x {
		x[i] *= invSum
	}
}

func RMSNorm(x []float32, weight []float32, dest []float32) {
	var sumSq float32
	for _, v := range x {
		sumSq += v * v
	}
	meanSq := sumSq / float32(len(x))
	rms := float32(1.0 / math.Sqrt(float64(meanSq+1e-5)))

	for i, v := range x {
		dest[i] = v * rms * weight[i]
	}
}

func SiLU(x float32) float32 {
	return x / (1.0 + float32(math.Exp(float64(-x))))
}
