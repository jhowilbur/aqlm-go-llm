package main

import (
	"runtime"
	"sync"
)

// ParallelMatVecBuffered performs matrix-vector multiplication using a provided LUT buffer
// to avoid allocations. It uses runtime.NumCPU() for parallelism.
func (l *Layer) ParallelMatVecBuffered(input []float32, output []float32, lut []float32) {
	// 1. Precompute Lookup Tables (LUT)
	// Input dimension is partitioned into blocks of VectorLength (8).
	// LUT shape: [NumBlocks][M][Entries]

	numBlocks := len(input) / l.VectorLength
	requiredLUTSize := numBlocks * l.M * l.Entries

	// Ensure provided buffer is large enough
	if len(lut) < requiredLUTSize {
		// Fallback or panic? For now, we assume caller handles it or we allocate.
		// To be safe in optimization phase:
		lut = make([]float32, requiredLUTSize)
	}

	// Calculate LUT
	// Parallelize LUT generation
	numCPU := runtime.NumCPU()
	var wgLUT sync.WaitGroup

	// Determine concurrency for LUT
	// Total work items = numBlocks
	workersLUT := numCPU
	blocksPerWorker := (numBlocks + workersLUT - 1) / workersLUT

	for w := 0; w < workersLUT; w++ {
		startBlock := w * blocksPerWorker
		if startBlock >= numBlocks {
			break
		}
		endBlock := startBlock + blocksPerWorker
		if endBlock > numBlocks {
			endBlock = numBlocks
		}

		wgLUT.Add(1)
		go func(start, end int) {
			defer wgLUT.Done()
			for b := start; b < end; b++ {
				// Input block
				inpStart := b * l.VectorLength
				inpBlock := input[inpStart : inpStart+l.VectorLength]

				// For each codebook

				// Unrolling M loops since M=2 usually
				for m := 0; m < l.M; m++ {
					// Codebook offset: m * entries * vecLen
					cbOffset := m * l.Entries * l.VectorLength

					baseLutIdx := (b * l.M * l.Entries) + (m * l.Entries)

					for code := 0; code < l.Entries; code++ {
						// Dot product
						vecOffset := cbOffset + (code * l.VectorLength)

						// Manually unroll vec length 8?
						// Assuming l.VectorLength == 8
						var sum float32
						if l.VectorLength == 8 {
							cbVec := l.Codebooks[vecOffset : vecOffset+8]
							sum = inpBlock[0]*cbVec[0] +
								inpBlock[1]*cbVec[1] +
								inpBlock[2]*cbVec[2] +
								inpBlock[3]*cbVec[3] +
								inpBlock[4]*cbVec[4] +
								inpBlock[5]*cbVec[5] +
								inpBlock[6]*cbVec[6] +
								inpBlock[7]*cbVec[7]
						} else {
							for k := 0; k < l.VectorLength; k++ {
								sum += inpBlock[k] * l.Codebooks[vecOffset+k]
							}
						}

						lut[baseLutIdx+code] = sum
					}
				}
			}
		}(startBlock, endBlock)
	}
	wgLUT.Wait()

	// 2. Accumulate results for each row
	numRows := len(output)
	rowsPerWorker := (numRows + numCPU - 1) / numCPU

	var wg sync.WaitGroup
	for w := 0; w < numCPU; w++ {
		startRow := w * rowsPerWorker
		if startRow >= numRows {
			break
		}
		endRow := startRow + rowsPerWorker
		if endRow > numRows {
			endRow = numRows
		}

		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()

			// Codes array is flattened: [Rows][NumBlocks][M]
			// We need to find the start index in Codes for `startRow`
			// Each row has `numBlocks * M` codes.
			rowCodesIdx := start * numBlocks * l.M

			for r := start; r < end; r++ {
				var sum float32

				// Iterate over blocks
				for b := 0; b < numBlocks; b++ {
					// M=0
					code0 := l.Codes[rowCodesIdx]
					lutIdx0 := (b * l.M * l.Entries) + (0 * l.Entries) + int(code0)
					sum += lut[lutIdx0]
					rowCodesIdx++

					// M=1
					code1 := l.Codes[rowCodesIdx]
					lutIdx1 := (b * l.M * l.Entries) + (1 * l.Entries) + int(code1)
					sum += lut[lutIdx1]
					rowCodesIdx++
				}
				output[r] = sum * l.Scales[r]
			}
		}(startRow, endRow)
	}
	wg.Wait()
}
