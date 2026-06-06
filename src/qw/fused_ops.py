import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_kernel(
    x_ptr,
    weight_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # Map program ID to row index
    row_idx = tl.program_id(0)

    # Adjust pointers to the start of the row
    x_ptr = x_ptr + row_idx * stride_x_row
    y_ptr = y_ptr + row_idx * stride_y_row

    # Calculate offsets for elements in the row
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols

    # Load x and weight
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # Compute Root Mean Square (RMS)
    x_sq = x * x
    mean_sq = tl.sum(x_sq, axis=0) / n_cols
    rsqrt = tl.math.rsqrt(mean_sq + eps)

    # Normalize and apply learned weight scaling
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y = x * rsqrt * weight

    # Store result, casting back to original dtype implicitly handled by triton
    tl.store(y_ptr + offsets, y, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Ultra-fast Fused RMSNorm using Triton.
    Operates in a single memory pass.
    """
    # Create output tensor of same shape
    y = torch.empty_like(x)

    # Number of rows (batch * sequence) and cols (hidden_size)
    n_rows = x.numel() // x.shape[-1]
    n_cols = x.shape[-1]

    # Block size must be a power of 2 for Triton
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # Launch Triton kernel with a 1D grid over the rows
    _fused_rmsnorm_kernel[(n_rows,)](
        x,
        weight,
        y,
        x.stride(-2) if x.dim() > 1 else 0,
        y.stride(-2) if y.dim() > 1 else 0,
        n_cols,
        eps,
        num_warps=8,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y


def apply_rope_inplace(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
):
    """
    Applies Rotary Positional Embeddings (RoPE) in-place to Queries and Keys.
    Essential for the 16 Softmax Gated Attention layers.
    """
    q_r = q[..., 0::2]
    q_i = q[..., 1::2]
    k_r = k[..., 0::2]
    k_i = k[..., 1::2]

    # Q rotation
    q_out_r = q_r * cos - q_i * sin
    q_out_i = q_r * sin + q_i * cos
    q[..., 0::2] = q_out_r
    q[..., 1::2] = q_out_i

    # K rotation
    k_out_r = k_r * cos - k_i * sin
    k_out_i = k_r * sin + k_i * cos
    k[..., 0::2] = k_out_r
    k[..., 1::2] = k_out_i

    return q, k
