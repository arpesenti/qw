# Optimization Plan: Qwen3.6 (27B Dense & 35B MoE) Inference Engine using `b12x`

This document outlines a step-by-step architectural and implementation plan for building a highly optimized, minimal inference engine for both the **Qwen3.6-27B (Dense)** and **Qwen3.6-35B-A3B (MoE)** models. It specifically targets NVIDIA's SM120/SM121 (Blackwell) architectures using the high-performance `b12x` CuTe kernel library.

## 1. Architectural Analysis

To achieve maximum performance, the engine must intimately match the unique structural elements of Qwen3.6-27B and the constraints of the `b12x` kernels:

**Model Characteristics (Qwen3.6 27B & 35B):**
- **Parameters**: 
  - 27B: Dense (Hidden Dim: 5120, 64 Layers).
  - 35B-A3B: Mixture-of-Experts (35B total, 3B active per token, 256 experts).
- **Hybrid Topology (Shared)**: 16 blocks of `[3 × (Gated DeltaNet → FFN) + 1 × (Gated Attention → FFN)]`.
- **Multi-Token Prediction (MTP)**: The architecture includes specialized MTP projection heads at the end of the transformer stack to predict multiple future tokens simultaneously, enabling self-speculative decoding.
- **Context**: 262k tokens.
- **State Management**: Requires managing *both* an RNN-like recurrent state for the Gated DeltaNet layers and a standard KV cache for the Gated Attention layers.

**Kernel Target (`b12x`):**
- **Hardware**: SM120 / SM121.
- **Precision**: Focuses on NVFP4 (and FP8) GEMMs.
- **Scope**: Designed as "runtime glue" for CuTe DSL, requiring us to build the engine around its GEMM APIs rather than relying on standard PyTorch `nn.Linear`.

## 2. Engine Design & Component Breakdown

Because we are building a *minimal* engine, we will bypass heavy frameworks (like vLLM or HF Transformers) and build a lightweight Python frontend with a PyBind11/C++ backend, strictly launching necessary kernels.

### A. Memory Management
- **Dual-State Cache Manager**: 
  - **DeltaNet State**: Pre-allocate contiguous chunks of memory for the linear attention states (fixed size per sequence, independent of context length).
  - **PagedAttention KV Cache**: For the 16 Gated Attention layers, implement a rigorous Paged KV memory allocator (allocating cache in fixed-size blocks). This is mandatory to prevent memory fragmentation and to enable Continuous Batching. To support the maximum 1M token context window, this cache will support **FP8 and NVFP4 quantization**, configured via a fixed setting at engine launch time.

### B. Compute Operations
1. **Dense & MoE Projections (Q, K, V, FFN Up/Down/Gate)**: 
   - Offload **100% of these** to `lukealonso/b12x` NVFP4/FP8 GEMM kernels. For the 35B MoE variant, we will utilize `b12x`'s specialized MoE API for the FFNs.
   - We will use the pre-quantized `unsloth/Qwen3.6-27B-NVFP4` or `unsloth/Qwen3.6-35B-A3B-NVFP4` safetensors directly, bypassing the need for offline FP16 to NVFP4 quantization.
2. **Gated DeltaNet**:
   - Integrate `QwenLM/FlashQLA`, a highly optimized linear attention kernel library built on TileLang specifically for the Gated Delta Network. This provides a 2-3x speedup over standard Triton kernels for chunked prefill and leverages hardware-friendly design for SM90+ (including our target SM120/121), eliminating the need for a custom implementation.
3. **Gated Attention**:
   - Instead of standard `flash-attention` (which lacks out-of-the-box SM12x consumer support and native gate fusion), we will integrate `HKUSTDial/flash-sparse-attention`. This library natively implements the specific Gated Attention (with $\alpha$ and $\delta$ gating) required by Qwen3.6 and is highly optimized.
4. **Norms & Activations**:
   - Fused RMSNorm and SwiGLU Triton kernels to keep launch overhead minimal.

### C. Execution Graph
- **CUDA Graphs**: To ensure the CPU is not the bottleneck, the entire decoding step must be captured in a CUDA Graph.
- Since the sequence of operations is static (`DeltaNet x3 -> Attn x1` repeated 16 times), graphing this execution topology will be highly efficient.

## 3. Step-by-Step Implementation Phases

### Phase 1: Model Loading & Layout Repacking
1. Download the specific MTP variants of the pre-quantized safetensors from Hugging Face (e.g., `unsloth/Qwen3.6-27B-MTP-NVFP4` or `unsloth/Qwen3.6-35B-A3B-MTP-NVFP4`).
2. Use `scitix/InstantTensor` to stream the weights directly into GPU memory via Direct I/O and GPUDirect Storage (GDS).
3. Parse the pre-quantized NVFP4 weight block layouts.
4. Verify and repack the weights into the specific blocked/tiled memory layouts required by the `b12x` CuTe GEMM kernels to avoid runtime transposes (if the Unsloth format differs slightly from b12x's expectation).

### Phase 2: Pre-compiled HF Kernels Pipeline
Instead of forcing end-users to compile complex C++ code, we will distribute pre-compiled binaries via the Hugging Face Kernels Hub:
1. **Compile for SM12x**: Clone `b12x`, `QwenLM/FlashQLA`, and `HKUSTDial/flash-sparse-attention`. Compile them targeting both `sm_120` and `sm_121` architectures.
2. **Publish to HF**: Package the `.so` binary extensions and publish them to `huggingface.co/kernels`.
3. **Dynamic Loading**: In `QwEngine`, use the `huggingface_hub` library to automatically download the appropriate pre-compiled `.so` file on the fly and load it via `torch.classes.load_library()`.
4. **Triton Fallbacks**: Write native Triton kernels for Fused RMSNorm + Scaling and RoPE.

### Phase 3: Engine Assembly & State Management
1. Build the `DualCacheManager` (Linear State + Paged KV) with launch-time toggles for FP8/NVFP4 quantization.
2. Construct the layer loop: dispatching `b12x` GEMMs (branching between Dense and MoE APIs based on the loaded model), routing outputs to the DeltaNet kernel, and routing outputs to the Attention kernel on every 4th layer.
3. Implement the decoding loop:
   - **Chunked Prefill**: Process long context prompts in chunks (e.g., 4096 tokens) to prevent activation memory blowup.
   - **MTP Speculative Decode Phase**: 
     - Generate a draft of 2-4 future tokens simultaneously using the MTP projection heads.
     - Execute a verification forward pass to validate the drafted tokens against the main model logic.
     - Yield accepted tokens and update states/caches accordingly.

### Phase 4: Optimization & Serving
1. Wrap the decode loop in CUDA Graph capture.
2. Implement an **In-Flight / Continuous Batching Scheduler**. The engine must continuously cycle new requests into empty PagedAttention slots the moment a previous generation finishes, multiplying server throughput by 10x-20x under concurrent load.

## 4. Next Steps

If you agree with this architectural approach, our immediate next step should be **Phase 1**: writing the script to load the NVFP4 checkpoints and adapting the weights for `b12x` compatibility. 

Shall we begin by setting up the Python workspace and writing the checkpoint parser and memory layout repacker?
