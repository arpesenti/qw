#!/bin/bash
set -e

echo "======================================================="
echo "Compiling NVFP4-optimized kernels for Blackwell GPUs..."
echo "======================================================="

# Set target Blackwell architectures
export TORCH_CUDA_ARCH_LIST="12.0;12.1"
export CUDAARCHS="120;121"

# Set CuTe / TileLang specific architecture flags to ensure NVFP4 support
export CUTE_DSL_ARCH="sm_120a"

BUILD_DIR="kernels_build"
WHEELS_DIR="$BUILD_DIR/wheels"

mkdir -p "$WHEELS_DIR"

echo "[1/3] Cloning and compiling lukealonso/b12x (NVFP4 Dense/MoE GEMMs)..."
if [ ! -d "$BUILD_DIR/b12x" ]; then
    git clone https://github.com/lukealonso/b12x.git "$BUILD_DIR/b12x"
fi
cd "$BUILD_DIR/b12x"
# Build the wheel without installing it
uv run pip wheel . --no-deps --wheel-dir ../wheels
cd ../..

echo "[2/3] Cloning and compiling QwenLM/FlashQLA (Gated DeltaNet)..."
if [ ! -d "$BUILD_DIR/FlashQLA" ]; then
    git clone https://github.com/QwenLM/FlashQLA.git "$BUILD_DIR/FlashQLA"
fi
cd "$BUILD_DIR/FlashQLA"
uv run pip wheel . --no-deps --wheel-dir ../wheels
cd ../..

echo "[3/3] Cloning and compiling HKUSTDial/flash-sparse-attention (Gated Attention)..."
if [ ! -d "$BUILD_DIR/flash-sparse-attention" ]; then
    git clone https://github.com/HKUSTDial/flash-sparse-attention.git "$BUILD_DIR/flash-sparse-attention"
fi
cd "$BUILD_DIR/flash-sparse-attention"
uv run pip wheel . --no-deps --wheel-dir ../wheels
cd ../..

echo "===================================================="
echo " Compilation Complete! "
echo " Built wheels are located in: $WHEELS_DIR "
echo "===================================================="
