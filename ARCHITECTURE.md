# Architecture Documentation: AQLM Go Inference Engine

## HIGH LEVEL UNDERSTANDING

The **AQLM Go Inference Engine** is a custom-built, pure Go implementation of a Transformer-based Large Language Model (LLM) inference runtime. It is specifically designed to run **Llama 3.2 1B** models quantized using **AQLM (Adaptive Quantization Learning Method)**.

The system loads model weights from `.safetensors` files, initializes a custom Transformer engine, and provides an interactive chat interface. Key performance optimizations include parallelized matrix codebook lookups for AQLM dequantization and concurrent execution of attention heads.

```mermaid
graph TD
    User[User Input] -->|Text| Tokenizer
    Tokenizer -->|Token IDs| ChatLoop[Chat Loop]
    
    subgraph "Inference Engine"
        ChatLoop -->|Tokens| Transformer
        Transformer -->|Embedding Lookup| Embeddings
        Transformer -->|Forward Pass| Layers
        
        subgraph "Llama Layer"
            Layers -->|Normalize| RMSNorm
            RMSNorm -->|Parallel| Attn[Attention Block]
            RMSNorm -->|Parallel| MLP[MLP Block]
            
            Attn -->|Q,K,V Proj| AQLM_QM[AQLM Quantized MatMul]
            Attn -->|RoPE| Rotary[Rotary Positional Embeddings]
            Attn -->|GQA| GQA[Grouped Query Attention]
            
            MLP -->|Gate, Up Proj| AQLM_MM[AQLM Quantized MatMul]
            MLP -->|SiLU| Activation
        end
        
        Layers -->|Logits| Norm[Final Norm]
    end
    
    Norm -->|Logits| Sampler
    Sampler -->|Next Token| Decoder
    Decoder -->|Text| User
```

## Technology Stack

*   **Language**: Go (Golang) 1.20+
*   **Model Format**: SafeTensors (`github.com/nlpodyssey/safetensors`)
*   **Architecture**: Transformer (Llama 3.2 variant)
*   **Quantization**: AQLM (Adaptive Quantization Learning Method) - 2-codebook, 8-bit vector quantization.
*   **Dependencies**:
    *   `github.com/nlpodyssey/safetensors`: For efficient, safe weight loading.
    *   Standard Dictionary (`math`, `sync`, `encoding/binary`, `os`).

## Design Decisions

### 1. Pure Go Implementation
**Decision**: Implementing the entire engine in Go without C/C++ bindings (like `llama.cpp`).
**Rationale**: Simplifies the build process, ensures memory safety, and leverages Go's native concurrency primitives (`goroutines`, `channels`) for parallelizing tensor operations. It makes the codebase easy to read and modify for Go developers.

### 2. Custom AQLM Integration
**Decision**: Manually implementing AQLM dequantization logic ([aqlm_logic.go](file:///home/wilbur/wilbur/estudos/golang/aqlm-go/aqlm_logic.go)) rather than using a library.
**Rationale**: AQLM uses a unique codebook-based quantization that requires specialized decoding (Look-Up Tables) during matrix multiplication. A custom implementation allows for fine-tuned optimization, such as precomputing LUTs per block to speed up the dot product.

### 3. Parallelized Matrix Operations
**Decision**: Using `sync.WaitGroup` to parallelize matrix-vector multiplications across AQLM layers and the final output projection.
**Rationale**: Inference is compute-bound. Splitting the workload (e.g., Q, K, V projections, and vocabulary projection) across available CPU cores significantly reduces latency per token.

### 4. Buffered Memory Management
**Decision**: Reusing Look-Up Table (LUT) buffers ([aqlm_buffered.go](file:///home/wilbur/wilbur/estudos/golang/aqlm-go/aqlm_buffered.go)) during matrix multiplication.
**Rationale**: Generative tokens require repeated forward passes. Allocating new LUTs for every layer at every step creates significant GC pressure. Reusing a pre-allocated "scratchpad" buffer reduces allocations to near zero during the hot path.

### 5. Manual Loop Unrolling
**Decision**: Hard-coding dot product summation for vector length 8.
**Rationale**: The specific AQLM configuration uses a codebook vector size of 8. manually unrolling this inner loop eliminates loop overhead and allows the Go compiler to generate more efficient machine code.

### 4. Simplified Tokenizer
**Decision**: Using a basic whitespace/punctuation splitter instead of a full BPE library for the prototype.
**Rationale**: Reduces complexity for the initial "getting started" phase. *Note: This is a limitation for production quality but sufficient for dev/debug.*

## Getting Started

### Prerequisites
*   Go 1.21 or higher installed.
*   AQLM Quantized Llama 3.2 1B Model files (`model.safetensors`, `tokenizer.json`) placed in `./models/llama-3.2-1b-aqlm/`.

### Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/your-repo/aqlm-go.git
    cd aqlm-go
    ```
2.  Install dependencies:
    ```bash
    go mod tidy
    ```

### Running the Model
To start an interactive chat session:
```bash
go run .
```
You can also provide an initial prompt:
```bash
go run . "Tell me a joke about programming."
```

## Entry Points

### `main.go`
The primary entry point. It orchestrates the entire lifecycle:
1.  **Initialization**: Loads the tokenizer and model weights.
2.  **Model Construction**: Builds the `Transformer` struct and loads weights into `AQLMLayer` instances.
3.  **Chat Loop**: Manages the REPL (Read-Eval-Print Loop) for user interaction, handling input encoding, iterative forward passes, parallelized output projection, sampling, and output decoding.

### Key Initialization
*   `LoadTokenizer(path)`: Parses `tokenizer.json`.
*   `loadTensorAsFloat32(...)`: Helper to load specific tensors from the SafeTensors file.
*   `t := &Transformer{...}`: Initializes the model state.

## Components

### Inference Engine (`engine.go`)
The core runtime.
*   **Transformer Struct**: Holds the global state (embeddings, layers, KV cache).
*   **Forward**: Executes one step of the model for a given token position. It sequentially passes data through all `LlamaLayer`s.
*   **LlamaLayer**: Represents a single layer containing:
    *   **Attention**: Self-attention with RoPE (Rotary Embeddings) and GQA (Grouped Query Attention).
    *   **MLP**: Feed-forward network with SwiGLU activation.
*   **KV Cache**: Optimized storage for Key/Value pairs to avoid recomputing past tokens.

### AQLM Logic (`aqlm_logic.go`, `aqlm_buffered.go`)
Handles the math for Quantized Matrix Multiplication.
*   **AQLMLayer**: Stores encoded weights (`Codes`) and codebooks.
*   **ParallelMatVecBuffered**: The optimized hot path (in `aqlm_buffered.go`).
    *   **Buffered LUT**: Accepts a pre-allocated slice to store intermediate dot products, avoiding heap allocations.
    *   **Loop Unrolling**: Contains manual unrolling for the specific vector length (8) used by this model.
*   **ParallelMatVec**: The reference implementation (in `aqlm_logic.go`).
    1.  **LUT Generation**: Pre-calculates dot products between input vectors and all codebook entries.
    2.  **Accumulation**: Sums up values from the LUTs based on the quantized indices (`Codes`) to produce the output vector.

### Tokenizer (`tokenizer.go`)
Handles text <-> integer conversion.
*   **Encode**: Converts string input into a sequence of token IDs. currently uses a heuristic-based approach.
*   **Decode**: Converts token IDs back to strings, handling special tokens like `<NEWLINE_TOKEN>`.

### SafeTensors Loader
Uses the `safetensors` library to memory-map or read the binary weight files, ensuring fast startup times and low memory overhead during loading.

## Code Map

```
/
├── main.go           # Entry point: Interface, Loop, Model wiring
├── engine.go         # Transformer architecture & Forward pass (uses Buffered AQLM)
├── aqlm_logic.go     # AQLM Data structures & Basic logic
├── aqlm_buffered.go  # Optimized, Zero-Alloc Matrix Multiplication
├── tokenizer.go      # Text processing (Encode/Decode)

├── math_util.go      # Helper/Utility math functions
├── go.mod            # Dependencies
└── models/           # Directory for model weights
    └── llama-3.2.../ # Specific model folder
```
