# AQLM Go Inference Engine

A pure Go implementation of a Transformer-based Large Language Model (LLM) inference runtime, specifically designed to run **Llama 3.2 1B** models quantized using **AQLM (Adaptive Quantization Learning Method)**.

## Features

- Pure Go implementation with no C/C++ dependencies
- Custom AQLM dequantization with optimized codebook lookups
- Parallelized matrix operations using Go's native concurrency
- Interactive chat interface with conversation history
- Memory-efficient KV cache for fast token generation
- SafeTensors format support for efficient model loading

## Prerequisites

- **Go 1.25.5 or higher**
- **Python 3** (standard library only) to download the model
- **AQLM Quantized Llama 3.2 1B Model** files in `./models/llama-3.2-1b-aqlm/`:
  - `model.safetensors` - Model weights
  - `tokenizer.json` - Tokenizer configuration

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/jhowilbur/aqlm-go-llm.git
cd aqlm-go-llm
go mod download
```

### Download the model

```bash
python3 scripts/download_model.py
```

This downloads about 1.3 GB and writes `models/llama-3.2-1b-aqlm/model.safetensors`,
`tokenizer.json` and `config.json`. No single-file copy of this model is published, so the
script fetches the 370 per-tensor files the engine needs from
[galqiwi/llama-3.2-1b-aqlm-pv-2x8-f32-int8-and-nf4-emb](https://huggingface.co/galqiwi/llama-3.2-1b-aqlm-pv-2x8-f32-int8-and-nf4-emb)
(AQLM-PV, 2 codebooks x 8 bits) and merges them. The tokenizer comes from
[unsloth/Llama-3.2-1B-Instruct](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct), an ungated
copy of Meta's. If it stops halfway, run it again: finished pieces are skipped.

## Testing

```bash
go test -short ./...   # unit tests, no model needed (well under a second)
go test ./...          # also runs the real model end to end (~5 s, ~4 GB RAM)
```

The unit tests check the AQLM matrix multiply against a naive dequantize-then-multiply
reference, safetensors loading (uint8 and int16 codes), F32/BF16/F16 conversion, RoPE,
RMSNorm, softmax, SiLU, top-p sampling, logits projection and the tokenizer. The real-model
test asks "What is the capital of France?" with greedy decoding and expects "Paris"; it is
skipped automatically when the model has not been downloaded.

## Running the Project

### Option 1: Using `go run` (Development)

The simplest way to run the project for development and testing:

```bash
go run .
```

This will:
1. Load the tokenizer from `./models/llama-3.2-1b-aqlm/tokenizer.json`
2. Load model weights from `./models/llama-3.2-1b-aqlm/model.safetensors`
3. Initialize the transformer engine with 16 layers
4. Start an interactive chat session

#### Debug Mode

To see the conversation context and token details:

```bash
go run . -debug
```

#### Building a Binary

For better performance, compile the binary first:

```bash
go build -o aqlm-inference .
./aqlm-inference
```

### Option 2: Using Docker

Docker provides a consistent runtime environment and easier deployment.

#### Build the Docker Image

```bash
docker build -t aqlm-inference .
```

The Dockerfile uses a multi-stage build:
- **Stage 1**: Compiles the Go binary in a `golang:1.25-alpine` container
- **Stage 2**: Creates a minimal `scratch` image with only the binary

#### Run with Docker

You **must** mount the models directory as a volume since the Docker image doesn't include model files:

```bash
docker run -it \
  -v $(pwd)/models:/app/models \
  aqlm-inference
```

**Explanation:**
- `-it` - Interactive mode with terminal
- `-v $(pwd)/models:/app/models` - Mounts your local `models/` directory to `/app/models` in the container
- `aqlm-inference` - The image name

#### Docker with Debug Mode

```bash
docker run -it \
  -v $(pwd)/models:/app/models \
  aqlm-inference -debug
```

## Usage

Once running, you'll see:

```
Loading tokenizer...
Loading model from ./models/llama-3.2-1b-aqlm/model.safetensors ...
Loading Embeddings...
Loading Layers...
................
Layers Loaded.
Prefilling system prompt... Done.

--- LLM Chat Start ---
Type 'exit' or 'quit' to end the session.

User: 
```

Type your message and press Enter. The AI will respond using the loaded model.

### Example Interaction

```
User: What is the capital of France?
AI: The capital of France is Paris.

User: Tell me a fun fact about it.
AI: Paris is known as the "City of Light" because it was one of the first European cities to use gas street lighting extensively.

User: exit
Bye!
```

## Project Structure

```
.
├── main.go              # Entry point: chat loop
├── model.go             # LoadModel: reads the safetensors weights
├── engine.go            # Transformer architecture and forward pass
├── aqlm_buffered.go     # Optimized zero-allocation matrix multiplication
├── layer.go             # Layer definitions and structures
├── math.go              # Mathematical utilities
├── tokenizer.go         # Text encoding/decoding
├── go.mod               # Go module dependencies
├── go.sum               # Dependency checksums
├── Dockerfile           # Multi-stage Docker build
├── ARCHITECTURE.md      # Detailed architecture documentation
├── *_test.go            # Unit tests and the real-model test
├── gliner/              # Pure-Go GLiNER zero-shot NER (tokenizer, DeBERTa, span head)
├── par/                 # Persistent spinning worker pool for parallel loops
├── cmd/gliner/          # GLiNER command-line tool
├── scripts/
│   ├── download_model.py  # Downloads and merges the model weights
│   └── gliner_export.py   # Exports GLiNER weights, tokenizer and test oracle
└── models/
    └── llama-3.2-1b-aqlm/
        ├── model.safetensors
        ├── tokenizer.json
        └── config.json
```

## Qwen4-35B-A3B (GGUF) engine

Besides the AQLM Llama engine, the repo runs **Qwen4-35B-A3B** (GGUF arch `qwen4exp`) in pure Go, with
an optional GPU path that still needs no cgo and no CUDA toolkit.

| Package | What it does |
|---|---|
| `gguf/` | Memory-mapped GGUF reader (split files merged automatically) |
| `quant/` | Dequantization, dot products and parallel mat-vec for the llama.cpp quant types (F32/F16/BF16, Q4_0…Q8_0, K-quants, IQ2/IQ3/IQ4), bit-exact against gguf-py |
| `bpe/` | Qwen4 byte-level BPE tokenizer and chat template, token-exact against llama.cpp |
| `qwen4/` | The model: hyper-connections (4 streams), Gated DeltaNet linear attention, gated full attention, 256-expert MoE with a shared expert, PLE n-gram embeddings |
| `cuda/` | NVIDIA driver bindings through [purego](https://github.com/ebitengine/purego) plus hand-written PTX kernels (int8 mat-vec, IQ2/IQ3 experts, Gated DeltaNet, hyper-connection mixer) |
| `cmd/qwen4/` | Command-line chat / completion |

Put the model under `models/qwen4/` (or pass `-m` / set `QWEN4_MODEL`). Build with
`GOEXPERIMENT=simd` (Go 1.26+) for the AVX2 expert kernels on amd64; without it a scalar fallback is used.

```bash
GOEXPERIMENT=simd go build -o qwen4 ./cmd/qwen4
./qwen4 -p "What is the capital of France?"          # CPU only
./qwen4 -gpu -p "Explain why the sky is blue."      # dense weights on the GPU, experts on the CPU
./qwen4 -raw -p "The capital of France is" -n 16    # plain continuation, no chat template
./qwen4 -gpu                                        # interactive chat
```

With `-gpu` the dense weights (attention, linear attention, hyper-connection mixers, shared experts and
the output head, about 2.4 GB as int8 with one scale per 32 weights) are uploaded to GPU 0, and the
linear-attention layers and mixers run whole on the GPU with their state kept there. The remaining
memory holds a per-layer cache of the most used routed experts in their GGUF format (least-frequently
used replacement); experts that miss the cache run on the CPU with integer q8_K dots while the GPU works.
`-gpu-mem` caps the dense upload in MiB.

Measured on a Ryzen 5 7500F + RTX 4060 with the unsloth UD-IQ2_XXS file (23.4 GB):

| Mode | Decode |
|---|---|
| CPU only | ~3 tok/s |
| `-gpu` (dense weights only, before the expert cache) | ~6–7.5 tok/s |
| `-gpu` with expert cache (98 slots × 40 layers) | ~30 tok/s over 192 tokens, ~36 tok/s once the cache is warm |
| `-gpu`, chained decode (residual streams stay on the GPU) | ~46 tok/s over 256 tokens (39 unchained, same run) |
| `-gpu`, chained, k-quant matrices kept in their GGUF format | ~55 tok/s over 256 tokens (46.2 with int8, same run) |
| `-gpu`, + shared expert overlapped with the host's routing | ~59 tok/s over 256 tokens (55.4 without, same run) |
| `-gpu`, + full attention on the GPU at every context length | ~62 tok/s over 256 tokens (57.1 with it on the CPU below 512, same run) |

On load, the routed experts' pages are mapped in the background (`MADV_POPULATE_READ`, ~1 s). The
first copy of an expert out of the file otherwise takes a page fault per 4 KiB: 182 µs instead of 33 µs
for a 0.8 MB expert. That gives +3% decode (37.4 → 38.5 tok/s, RTX 4060).

**Chained decode** (`qwen4/gpu_chain.go`, on by default, `ChainDecode`). Each token used to make 274
host round trips: every block copied its input up, ran, and copied its output back for the CPU to do
the norm and the residual update. Now the residual streams stay on the device: the grouped RMS norm,
the residual combine and the MoE output combine run as kernels (`cuda/chain.go`), and a
linear-attention layer syncs once, to read the 256 router logits for the CPU's top-8 and the expert
cache. Full-attention layers sync twice (their attention runs on the CPU at short contexts). That is
136 device calls per token instead of 274, and decode goes from 38.9 to 46.1 tok/s (+18.6%, three
alternating 256-token runs). The kernels repeat the host's float32 arithmetic operation for operation
(its `expf`, no fused multiply-adds, the norm's sum in float64), so the output does not change:
`TestChainLayers` checks every layer's residual and 40 steps of logits bit for bit against the host
path, and batched prefill still matches token-by-token decode exactly.

What is left is GPU time: with CUDA events around each call, the device is busy ~20 ms of the ~22 ms
per token. CUDA graphs would only remove kernel-launch cost, which is now hidden behind the kernels
(1,200 launches at 2.4 µs each against 16 µs per kernel on average), so they were not built. The next
lever is bytes: the dense weights are re-quantized to int8 + a scale per 32 (9 bits per weight), more
than their GGUF k-quants.

**Native k-quants** (`cuda/kquant.go`, on by default, `NativeKQuant`). The Q4_K, Q5_K and Q6_K
matrices used to be re-quantized to int8 + a scale per 32 (9 bits per weight); now the GPU reads them
in their GGUF format (4.5, 5.5 and 6.6 bits). Per token that is about 1,300 MB instead of 2,200 MB for these
181 matrices, and the ~900 MB of VRAM it frees holds more expert slots (107 per layer instead of 95).
The kernels decode the blocks on the GPU: eight lanes share a 256-weight block, each lane loads its
quant bytes in one or two vector loads, builds the 4-, 5- or 6-bit values with word-wide masks and
does `d·Σq·x − m·Σx` per sub-block, a warp per row. Q6_K blocks are 210 bytes, so they are repacked
on upload (the 208 bytes of quants and scales, then all the `d`s; same size) to keep loads aligned.
They reach 190–250 GB/s on the big shapes: 12288×2048 takes 66, 72 and 83 µs as Q4_K, Q5_K and Q6_K,
against 113 µs as int8. Matrices of 256 columns stay int8: with one block per row the kernels leave
three quarters of each warp idle. Batched prefill uses the same generated kernels for 2–16 tokens, so
prefill still matches decode bit for bit. Decode goes from 46.2 to 55.4 tok/s (+20%, three alternating
256-token runs), and the logits get closer to llama.cpp: argmax agrees on 50 of 50 steps, mean
|Δ logprob| 0.016 (0.017 with int8).

**Shared expert during routing** (`OverlapShared`). The host has to see the router's logits to
pick the 8 experts and run the expert cache, so every layer waits for them. That wait used to drain
the GPU: it sat idle while the host did top-8 and planned the cache. Now the logits' readback is
followed by a CUDA event and the shared expert's kernels (it needs no routing). The host waits on the
event, not on the whole stream, so the GPU computes the shared expert during the host's routing.
Decode goes from 55.4 to 58.8 tok/s (+6%, three alternating 256-token runs), and the output is
unchanged bit for bit. A per-kernel timer (`QWEN4_PROF=kernels` in `TestDecodeSpeed`, CUDA events
around every launch) gives the remaining split: ~15 ms of kernels per token, of which the
hyper-connection mixers take 3.8 ms, the three big k-quant shapes 4.7 ms and the routed experts 2.4 ms.

**Full attention on the GPU from the first token** (`AttnGPUMin`, now 0). Short contexts used to
run their attention on the CPU (below 512 positions), which was cheaper before the decode was
chained. Now that path costs a second sync per full-attention layer, and the GPU wins at every length:
62.4 against 57.1 tok/s over 256 tokens, 49.3 against 47.9 over 32 (alternating runs). Argmax still
agrees with llama.cpp on 50 of 50 steps, and prefill still matches decode bit for bit.

**Tried and reverted: two-chunk unrolled int8 kernel and two rows per warp for 256-column
matrices.** Bit-identical and 30–45% faster when the same matrix is timed in a loop, but no faster
in decode. In the loop the 2.4 MB hyper-connection matrices stay in the 24 MB L2 cache; in decode they
come cold from DRAM. There they already run at ~170 GB/s plus the 3–4 µs that every kernel pays to
start. What is left in the ~15 ms of kernels is mostly that start-up cost over ~1,200 small launches
per token. Fusing kernels is the next lever, at about 0.1–0.3 ms per fusion. The first fusion
(`FuseHCAct`): the mixer's down projection now ends with `hc_act`'s own instructions, which saves
81 launches per token. That is +0.7% (62.2 against 61.7 tok/s), and the output is bit-identical.

**Tried and reverted: cross-layer expert prefetch** (commit `efc2e30`). Layer l+1's router applied to
layer l's FFN input predicts its experts (recall@8 62%, @16 80%, `TestPrefetchAccuracy`), and a
16-expert prefetch would catch 71% of the cache misses. Uploading the guesses on a second stream was
still 6–7% slower on a PCIe 4.0 x8 RTX 4060. Fewer than half of the prefetched experts were then used,
so the wrong guesses' bus time cost more than the misses saved.

Correctness: `qwen4/model_test.go` replays greedy runs recorded from llama.cpp b13171
(`qwen4/testdata/oracle.json`, made with `scripts/qwen4_oracle.py`) and checks every next token and its
log-probability, on the CPU and (with `QWEN4_GPU=6000`) on the GPU:

```bash
QWEN4_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf go test ./qwen4 -run TestMatchesLlamaCpp -v
QWEN4_GPU=6000 QWEN4_SPEED=1 go test ./qwen4 -run 'TestMatchesLlamaCpp|TestDecodeSpeed' -v
```

Not implemented yet: the QSA sparse indexer (it selects every token below 2,048 tokens of context, so
results are exact up to there) and MTP speculative decoding.

## GLiNER zero-shot NER (pure Go)

`gliner/` runs [GLiNER](https://github.com/urchade/GLiNER) `urchade/gliner_small-v2.1`
(Apache-2.0) with no Python, ONNX or cgo: Unigram tokenizer, DeBERTa-v3 encoder with
disentangled relative attention, BiLSTM, span head and greedy decoding, all in Go.

```bash
# one-time export (needs the gliner Python package): writes models/gliner/gliner_small-v2.1
python scripts/gliner_export.py            # add --oracle to regenerate gliner/testdata
GOEXPERIMENT=simd go run ./cmd/gliner -labels person,organization,date,location \
  "Ada Lovelace worked with Charles Babbage in London in 1843."
```

What makes it fast:

- **Factored span head.** The span MLP `L2·relu(L1·[relu(s_i); relu(e_j)] + b1) + b2` is
  scored as `u_c·relu(a_i + b_j) + e_c` with `a_i`, `b_j` computed once per word and
  `u_c = L2ᵀp_c` once per label. It is exact, and the head does ~190× fewer multiply-adds.
- **Position projections at load.** DeBERTa's `posK`/`posQ` do not depend on the input,
  so they are computed once per layer when the model loads.
- **Packed AVX-512 kernels** (`GOEXPERIMENT=simd`, `simd/archsimd`): weights are stored as
  contiguous `[k][32]` panels, and a 4×32 broadcast kernel uses 8 accumulators (Go
  allocates 16 vector registers; 6×32 and dot-product kernels spill and run slower).
  Attention matrices are zero-padded to 32 columns, so there are no scalar tails.
- **Float32 erf/exp** (rational erf, Cephes exp) vectorised for GELU and softmax.
- **Persistent worker pool** (`par/`): spinning workers take parallel loops at ~0.3 µs
  instead of ~0.9 µs for goroutines + WaitGroup.

Checked against the Python package on 9 cases (`gliner/testdata/oracle.json`): token ids
match exactly, encoder outputs differ by ≤4e-6, logits by ≤6e-5, and every entity
(text, label, offsets, score ±1e-3) is identical, in both the SIMD and the portable build.

| Ryzen 5 7500F, CPU only | short (23 tokens) | long (204 tokens) |
|---|---|---|
| Python GLiNER 0.2.30, torch, best thread count (6) | 27.8 ms | 83.0 ms |
| Go, `GOEXPERIMENT=simd`, 12 threads | 9.9 ms | 73.7 ms |
| Go, `GOEXPERIMENT=simd`, 6 threads | 10.0 ms | 83.5 ms |

```bash
GOEXPERIMENT=simd go test ./gliner/                          # oracle tests (skip without the model)
GOEXPERIMENT=simd go test -run x -bench Predict ./gliner/    # timings above
```

## Performance Notes

- **Generation Speed**: about 11-16 tokens/second greedy decoding on a Ryzen 5 7500F
  (6 cores / 12 threads), measured while the machine was also busy with other jobs
  (the original kernel measured 8-10.5 tokens/second in the same runs).
- **Memory Usage**: about 4 GB RAM peak (the float32 output head alone is 1 GB)
- **Parallelization**: Uses all available CPU cores; idle cores pick up the next chunk of work

### Benchmarking

```bash
go build -o aqlm-inference .
./aqlm-inference -bench "Write a short paragraph about the history of Paris." -bench-tokens 60
./aqlm-inference -bench "..." -cpuprofile cpu.prof   # then: go tool pprof -top aqlm-inference cpu.prof
go test -run XXX -bench MatVec .                     # kernel micro-benchmarks
```

`-bench` uses greedy decoding, so the text is deterministic and can be compared between versions.

### Where the time goes

On CPU in pure Go this engine is limited by arithmetic, not memory: about 98% of decode time
is three loops: AQLM lookup-and-sum (~56%), the output head (~27%) and building the lookup
tables (~11%). The attention matrix kernel moves about 3 GB/s of codes, far below RAM bandwidth.
That is why GPU tricks that trade extra compute for fewer memory reads (speculative decoding
such as DFlash, batched verification) do not speed it up: checking k drafted tokens costs about
k times the lookups. The kernel optimizations used instead:

- codebooks stored transposed (`[M][8][256]`) so each lookup table is built from contiguous rows
- rows summed four at a time over cache-sized tiles (64 blocks = 128 KB of lookup table)
- bounds checks removed with fixed-size array views (uint8 codes index `[256]float32` directly)
- Q/K/V and Gate/Up run in one parallel phase each, with dynamic work chunks
- the output head uses four independent accumulators
- top-p sampling sorts only tokens that can reach the nucleus instead of all 128,256

## Configuration

The model configuration is hardcoded in `main.go`:

```go
t := &Transformer{
    HiddenDim:  2048,   // Llama 3.2 1B hidden dimension
    VocabSize:  128256, // Llama 3.2 vocabulary size
    Layers:     make([]*LlamaLayer, 16), // 16 transformer layers
    ...
}
```

Generation parameters in the sampling function:
- **Temperature**: 0.7 (controls randomness)
- **Top-P**: 0.9 (nucleus sampling threshold)
- **Max Tokens**: 200 per response

## Troubleshooting

### Model files not found

```
Failed to read model: open ./models/llama-3.2-1b-aqlm/model.safetensors: no such file or directory
```

**Solution**: Ensure model files are in the correct directory structure.

### Out of memory

**Solution**: The 1B model requires ~2-3GB RAM. Close other applications or use a machine with more memory.

### Docker volume mount issues

**Solution**: Use absolute paths or ensure you're running from the project root:

```bash
docker run -it -v /absolute/path/to/models:/app/models aqlm-inference
```

## Architecture

For detailed architecture documentation, see [ARCHITECTURE.md](ARCHITECTURE.md).

Key components:
- **AQLM Quantization**: 2-codebook, 8-bit vector quantization for efficient inference
- **Grouped Query Attention (GQA)**: Optimized attention mechanism
- **RoPE**: Rotary Positional Embeddings for position encoding
- **KV Cache**: Stores past key-value pairs to avoid recomputation

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]
