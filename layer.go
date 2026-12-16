package main

import (
	"encoding/binary"
	"fmt"
	"math"

	"sync" // Added for ParallelMatVec

	"github.com/nlpodyssey/safetensors"
)

// AQLMLayer matches the [2 256 1 8] structure from your output
type Layer struct {
	M            int       // Number of codebooks (2)
	Entries      int       // Entries per codebook (256)
	VectorLength int       // Vector dimension (8)
	Codebooks    []float32 // Flattened [2 * 256 * 8]
	Scales       []float32 // [2048]
	Codes        []uint8   // Quantized indices

	cbOnce sync.Once // guards cbT
	cbT    []float32 // codebooks transposed to [M][VectorLength][Entries]
}

func LoadAQLM(st safetensors.SafeTensors, prefix string) (*Layer, error) {
	// 1. Load Codebooks [2, 256, 1, 8]
	cbTensor, found := st.Tensor(prefix + ".codebooks")
	if !found {
		return nil, fmt.Errorf("codebooks not found for %s", prefix)
	}
	cbData := BytesToFloat32(cbTensor.Data(), prod(cbTensor.Shape()), cbTensor.DType())

	// 2. Load Scales [2048, 1, 1, 1]
	scaleTensor, found := st.Tensor(prefix + ".scales")
	if !found {
		return nil, fmt.Errorf("scales not found for %s", prefix)
	}
	scaleData := BytesToFloat32(scaleTensor.Data(), prod(scaleTensor.Shape()), scaleTensor.DType())

	// 3. Load Codes
	codesTensor, found := st.Tensor(prefix + ".codes")
	if !found {
		return nil, fmt.Errorf("codes not found for %s", prefix)
	}
	rawCodes := codesTensor.Data()

	// Helper to calculate product of shape

	codesCount := prod(codesTensor.Shape())

	if len(rawCodes) == codesCount*2 {
		// Convert Uint16 to Uint8 (assuming values < 256)
		// AQLM uses int16 codes.
		newCodes := make([]uint8, codesCount)
		for i := 0; i < codesCount; i++ {
			val := binary.LittleEndian.Uint16(rawCodes[i*2 : (i+1)*2])
			// Just cast to uint8.
			// In AQLM, indices are into codebooks of size 2^8=256 usually, so they fit in uint8.
			// But they are stored as int16.
			newCodes[i] = uint8(val)
		}
		rawCodes = newCodes
	} else if len(rawCodes) != codesCount {
		// Mismatch check
		// This case should ideally not happen if the dtype is correctly inferred or specified.
		// If it does, it means the raw byte length doesn't match either uint8 or uint16 interpretation.
		// For now, we'll proceed with rawCodes as is, assuming it's uint8.
	}

	return &Layer{
		M:            2,
		Entries:      256,
		VectorLength: 8,
		Codebooks:    cbData,
		Scales:       scaleData,
		Codes:        rawCodes,
	}, nil
}

// GetWeight reconstructs a single float32 weight
// Row is output dim, Col is input dim
func (l *Layer) GetWeight(r, c, inDim int) float32 {
	// AQLM Math: Scale(row) * Sum(Codebook[code])

	// Scale is per row (Output Channel)
	scale := l.Scales[r]

	// Find which code block this belongs to
	// We are in row 'r'.
	// The Codes matrix is [OutDim, InBlocks, M] flattened.
	// InBlocks = inDim / VectorLength
	blockIdx := c / l.VectorLength
	elementInVec := c % l.VectorLength

	// Flattened Index in Codes array:
	// Codes shape [Rows, Blocks, M]
	// Index = (r * NumBlocks * M) + (blockIdx * M)
	numBlocks := inDim / l.VectorLength
	baseIdx := (r * numBlocks * l.M) + (blockIdx * l.M)

	code1 := int(l.Codes[baseIdx])
	code2 := int(l.Codes[baseIdx+1])

	// Lookup in Codebooks
	// Codebook 1 start = 0
	// Codebook 2 start = 256 * 8
	c1Val := l.Codebooks[(0*l.Entries*l.VectorLength)+(code1*l.VectorLength)+elementInVec]
	c2Val := l.Codebooks[(1*l.Entries*l.VectorLength)+(code2*l.VectorLength)+elementInVec]

	return scale * (c1Val + c2Val)
}

// ParallelMatVec uses Goroutines to calculate the dot product in parallel using LUTs
func (l *Layer) ParallelMatVec(input []float32, output []float32) {
	// 1. Precompute Lookup Tables (LUT)
	// For each codebook (M=2), for each block of input, compute dot product with all 256 code vectors.
	// Input dimension is partitioned into blocks of VectorLength (8).
	// LUT shape: [NumBlocks][M][Entries]
	// However, we can flatten this for cache locality or ease of access.
	// Let's do: LUT[BlockIdx][M * Entries] -> flattening the inner part.

	numBlocks := len(input) / l.VectorLength

	// We need a LUT that stores float32 results.
	// Total size: NumBlocks * M * Entries
	// NumBlocks = 2048/8 = 256 (for example)
	// M = 2
	// Entries = 256
	// Size = 256 * 2 * 256 = 131,072 floats (approx 512KB), fits in L2/L3 cache easily.

	// Precompute LUT in parallel?
	// The precomputation is O(InputDim * Entries), whereas matrix mul is O(Rows * InputDim).
	// Since Rows >> Entries (usually), precomputation is cheap.
	// But let's parallelize it if possible or just keep it simple sequential first as it is much smaller than the matmul.

	lut := make([]float32, numBlocks*l.M*l.Entries)

	// We can parallelize LUT generation by blocks
	var wgLUT sync.WaitGroup
	workersLUT := 8
	blocksPerWorker := (numBlocks + workersLUT - 1) / workersLUT

	for w := 0; w < workersLUT; w++ {
		wgLUT.Add(1)
		go func(wId int) {
			defer wgLUT.Done()
			startBlock := wId * blocksPerWorker
			endBlock := startBlock + blocksPerWorker
			if endBlock > numBlocks {
				endBlock = numBlocks
			}

			for b := startBlock; b < endBlock; b++ {
				// Input block
				inpStart := b * l.VectorLength
				inpBlock := input[inpStart : inpStart+l.VectorLength]

				// For each codebook
				for m := 0; m < l.M; m++ {
					// Codebook offset
					// Codebooks are flattened [M * Entries * VectorLength]
					// Or usually [M, Entries, VectorLength] in our loading logic?
					// logic: l.Codebooks[(m*l.Entries*l.VectorLength)+(code*l.VectorLength)+elem]

					cbOffset := m * l.Entries * l.VectorLength

					for code := 0; code < l.Entries; code++ {
						// Dot product of inpBlock and Codebook[m][code]
						vecOffset := cbOffset + (code * l.VectorLength)

						var sum float32
						for k := 0; k < l.VectorLength; k++ {
							sum += inpBlock[k] * l.Codebooks[vecOffset+k]
						}

						// Store in LUT
						// LUT index: (b * M * Entries) + (m * Entries) + code
						lutIdx := (b * l.M * l.Entries) + (m * l.Entries) + code
						lut[lutIdx] = sum
					}
				}
			}
		}(w)
	}
	wgLUT.Wait()

	// 2. Accumulate results for each row
	numRows := len(output)
	numWorkers := 8
	rowsPerWorker := numRows / numWorkers

	var wg sync.WaitGroup
	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			startRow := workerID * rowsPerWorker
			endRow := startRow + rowsPerWorker
			if workerID == numWorkers-1 {
				endRow = numRows
			}

			// Codes layout: [Rows * NumBlocks * M] flattened
			// We iterate rows.
			for r := startRow; r < endRow; r++ {
				var sum float32

				// Base index for this row in 'Codes' array
				rowCodesIdx := r * numBlocks * l.M

				// Iterate over blocks
				for b := 0; b < numBlocks; b++ {
					// For each codebook
					for m := 0; m < l.M; m++ {
						// Get the code index from the Codes array
						code := l.Codes[rowCodesIdx]
						rowCodesIdx++ // Advance

						// Look up in LUT
						// LUT index matching the one we built: (b * M * Entries) + (m * Entries) + code
						lutIdx := (b * l.M * l.Entries) + (m * l.Entries) + int(code)

						sum += lut[lutIdx]
					}
				}
				output[r] = sum * l.Scales[r]
			}
		}(w)
	}
	wg.Wait()
}

func prod(shape []uint64) int {
	p := 1
	for _, s := range shape {
		p *= int(s)
	}
	return p
}

// BytesToFloat32 helper with BF16 and F16 support
func BytesToFloat32(data []byte, numElements int, dtype safetensors.DType) []float32 {
	res := make([]float32, numElements)
	if dtype == safetensors.F32 { // Assuming DType is a struct/interface, usually compare with constants directly or Kind()
		// Wait, DType is often an alias or struct.
		// safetensors-go likely uses constants.
		for i := 0; i < len(res); i++ {
			res[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4 : (i+1)*4]))
		}
	} else if dtype == safetensors.BF16 {
		// BF16 -> F32
		for i := 0; i < len(res); i++ {
			res[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(data[i*2:(i+1)*2])) << 16)
		}
	} else if dtype == safetensors.F16 {
		// F16 -> F32
		for i := 0; i < len(res); i++ {
			res[i] = float16ToFloat32(binary.LittleEndian.Uint16(data[i*2 : (i+1)*2]))
		}
	} else {
		// Fallback
		fmt.Printf("DEBUG: Unknown dtype %v, guessing based on size...\n", dtype)
		if len(data) == numElements*4 {
			for i := 0; i < len(res); i++ {
				res[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4 : (i+1)*4]))
			}
		} else if len(data) == numElements*2 {
			// Assume F16 effectively if we are stuck
			for i := 0; i < len(res); i++ {
				res[i] = float16ToFloat32(binary.LittleEndian.Uint16(data[i*2 : (i+1)*2]))
			}
		}
	}
	return res
}

func float16ToFloat32(b uint16) float32 {
	// Extract components
	sign := uint32(b&0x8000) << 16
	exponent := uint32(b&0x7C00) >> 10
	mantissa := uint32(b & 0x03FF)

	var outBits uint32

	if exponent == 0 {
		if mantissa == 0 {
			// Zero
			outBits = sign
		} else {
			// Subnormal
			// Normalize it
			m := mantissa
			e := 0
			for (m & 0x0400) == 0 {
				m <<= 1
				e--
			}
			exponent = uint32(127 - 15 + 1 + e)
			mantissa = m & 0x03FF
			outBits = sign | (exponent << 23) | (mantissa << 13)
		}
	} else if exponent == 0x1F {
		// Inf or NaN
		outBits = sign | 0xFF000000 | (mantissa << 13)
	} else {
		// Normal
		outBits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13)
	}

	return math.Float32frombits(outBits)
}
