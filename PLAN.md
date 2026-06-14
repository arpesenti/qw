# Optimization Plan: Qwen3.6 (27B Dense & 35B MoE) Inference Engine using `b12x`

This document outlines the step-by-step architectural and implementation plan for building a highly optimized, minimal inference engine for both the **Qwen3.6-27B (Dense)** and **Qwen3.6-35B-A3B (MoE)** models. It specifically targets NVIDIA's SM120/SM121 (Blackwell) architectures using the high-performance `b12x` CuTe kernel library.

## 1. Architectural Analysis (COMPLETED)

To achieve maximum performance, the engine matches the unique structural elements of Qwen3.6-27B and the constraints of the `b12x` kernels:

**Model Characteristics (Qwen3.6 27B & 35B):**
- **Parameters**: 27B Dense (Hidden Dim: 5120, 64 Layers).
- **Hybrid Topology**: 16 blocks of `[3 × (Gated DeltaNet → FFN) + 1 × (Gated Attention → FFN)]`.
- **Multi-Token Prediction (MTP)**: Specialized MTP projection heads at the end of the transformer stack to predict multiple future tokens simultaneously.

**Kernel Target (`b12x`):**
- **Hardware**: SM120 / SM121.
- **Precision**: NVFP4 (and FP8) GEMMs.

## 2. Engine Design & Component Breakdown (COMPLETED)

We built a lightweight Python frontend with a PyBind11/C++ backend, strictly launching necessary kernels.

### A. Memory Management [DONE]
- **HybridCache (`src/qw/cache.py`)**: 
  - **DeltaNet State**: Pre-allocated contiguous chunks of memory for the linear attention states.
   - **PagedAttention KV Cache**: Dynamic Paged KV memory allocator (allocating cache in fixed-size blocks). Uses `gpu_memory_max_gb` as the total GPU memory budget (weights + cache), with the cache size computed as the remainder after weights and states are allocated.

### B. Compute Operations [DONE]
1. **Dense & MoE Projections**: Integrated `b12x` NVFP4 GEMM kernels.
2. **Gated DeltaNet**: Integrated `flash-linear-attention` (`fla`) for stable, hardware-agnostic DeltaNet chunked evaluations and recurrent state inference.
3. **Gated Attention**: Scaffolding complete for `flash-sparse-attention`.
4. **Norms & Activations**: Native Triton kernels for Fused RMSNorm (`src/qw/fused_ops.py`).

### C. Execution Graph [DONE]
- **Continuous Batching Scheduler (`src/qw/scheduler.py`)**: An advanced scheduler that pools pending requests and manages dynamic physical memory allocations.
- **Master Generation Loop (`QwEngine.generate`)**: A highly optimized loop executing Continuous Batching prefill/decode phases simultaneously.

## 3. Step-by-Step Implementation Phases

### Phase 1: Model Loading & Zero-Copy Initialization [DONE]
1. **[X]** Utilize pre-quantized `unsloth/Qwen3.6-27B-NVFP4` safetensors.
2. **[X]** Use `InstantTensor` to stream the weights directly into GPU memory via zero-copy direct I/O.
3. **[X]** Fixed io_uring segmentation faults by falling back to robust `MMAP` backends.
4. **[X]** Validated Unsloth's pre-packed layout format matches `b12x`'s 32x32 interleaved expectation natively, eliminating the need for any C++ layout repacking or tile swizzling.

### Phase 2: Pre-compiled Kernels Pipeline [DONE]
1. **[X]** Wrote the compiler script (`scripts/compile_kernels.sh`) to patch and build `b12x`, and integrated `flash-linear-attention` (`fla`) targeting `sm_120`.
2. **[X]** Handled architecture memory checks by switching from TileLang to `fla` Triton kernels to bypass arbitrary SM90/120 shared-memory blocks.
3. **[X]** Packaged and installed the wheels into the environment automatically.

### Phase 3: Engine Assembly & State Management [DONE]
1. **[X]** Built the `HybridCache` (Linear State + Paged KV) with GiB-based `gpu_memory_max_gb`.
2. **[X]** Built the `QwTokenizer` wrapper (`src/qw/tokenizer.py`) utilizing fast HF tokenizers and chat templates.
3. **[X]** Constructed the core `QwEngine` layer loop mapping `b12x` GEMMs to DeltaNet and Softmax Attention paths.
4. **[X]** Built the `ContinuousBatchingScheduler` memory tracker and integrated it into the `QwEngine.generate()` loop.
5. **[X]** Scaffolded the Multi-Token Prediction (MTP) Speculative Decode pass.
6. **[X]** Implemented the full Pytest test suite (`tests/`) ensuring zero regressions across caching, tokenizer, scheduler, and generation loops.

## 4. Next Steps & Future Work (TODO)

With the core scaffolding, kernel integration, and scheduler complete, the next evolution of the project involves:

1. **API Server (`app.py`)**: Expose `QwEngine` over an OpenAI-compatible FastAPI/Uvicorn server.
2. **Real Weight Execution**: Download the full 26GB checkpoint to VRAM and benchmark actual throughput tokens/sec compared to standard vLLM.
3. **CUDA Graphs**: Wrap the `QwEngine.decode()` execution sequence in a persistent PyTorch CUDA Graph to reduce host-side CPU overhead to zero during generation.
