import pytest
import torch
from qw.fused_ops import rmsnorm, apply_rope_inplace

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_rmsnorm():
    x = torch.randn(2, 64, device="cuda", dtype=torch.float32)
    weight = torch.ones(64, device="cuda", dtype=torch.float32)
    
    y_custom = rmsnorm(x, weight, eps=1e-5)
    
    variance = x.pow(2).mean(-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + 1e-5)
    y_ref = x_norm * weight
    
    torch.testing.assert_close(y_custom, y_ref, rtol=1e-3, atol=1e-3)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_apply_rope_inplace():
    q = torch.randn(1, 2, 4, device="cuda")
    k = torch.randn(1, 2, 4, device="cuda")
    
    q_copy = q.clone()
    k_copy = k.clone()
    
    cos = torch.tensor([0.5, 0.5], device="cuda").view(1, 1, 2)
    sin = torch.tensor([0.1, 0.1], device="cuda").view(1, 1, 2)
    
    apply_rope_inplace(q, k, cos, sin)
    
    assert not torch.allclose(q, q_copy)
    assert not torch.allclose(k, k_copy)
    
    q_out_r = q_copy[..., 0::2] * cos - q_copy[..., 1::2] * sin
    q_out_i = q_copy[..., 0::2] * sin + q_copy[..., 1::2] * cos
    
    torch.testing.assert_close(q[..., 0::2], q_out_r)
    torch.testing.assert_close(q[..., 1::2], q_out_i)
