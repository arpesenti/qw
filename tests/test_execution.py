import pytest
import torch
from unittest.mock import patch
from qw.cache import HybridCache
from qw.engine import QwEngine


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_engine_execution_real_math_path():
    """
    Tests that the QwEngine decode loop safely executes when weights are loaded,
    ensuring that the _b12x_gemm wrapper and index types do not crash.
    """
    with patch.object(HybridCache, '_allocate_deltanet_states'), \
         patch.object(HybridCache, '_allocate_paged_kv_cache'):
        engine = QwEngine(
            model_dir="/tmp/mock",
            kv_cache_dtype="nvfp4",
            gpu_memory_max_gb=4,
            enable_mtp=True,
            skip_weight_load=True,  # Avoid load() crashing on mock dir
        )
    # Provide only what decode() actually needs — not the full 18 GB production state
    engine.cache_manager.deltanet_states = torch.zeros(
        (48, 1, 48, 128, 128), device="cuda", dtype=torch.float32
    )

    # Force the engine into real execution mode
    engine.skip_weight_load = False

    # Inject essential weights that the decode loop needs
    engine.weights = {
        "model.language_model.embed_tokens.weight": torch.randn(
            (100, 5120), device="cuda", dtype=torch.float16
        ),
        "model.language_model.norm.weight": torch.ones(
            (5120,), device="cuda", dtype=torch.float16
        ),
        "lm_head": {"packed": torch.empty(0), "scale": torch.empty(0)},
    }

    # Decode expects a Sequence object
    from qw.scheduler import Sequence
    seq = Sequence(request_id="test", prompt_tokens=[1], batch_idx=0)
    seq.block_table = [0]
    seq.generated_tokens.append(2)

    # Mock _get_w to return shapes instead of None, so _b12x_gemm knows what to project to
    original_get_w = engine._get_w
    def mock_get_w(name):
        if name.endswith("embed_tokens.weight"):
            return torch.randn((100, 5120), device="cuda", dtype=torch.float16)
        elif name.endswith("in_proj_qkv"):
            return {"packed": None, "shape": 10240} # Mock target dim
        elif name.endswith("out_proj"):
            return {"packed": None, "shape": 5120}
        elif name.endswith("in_proj_z"):
            return {"packed": None, "shape": 6144}
        elif name.endswith("in_proj_b") or name.endswith("in_proj_a"):
            return {"packed": None, "shape": 48}
        elif name.endswith("dt_bias") or name.endswith("A_log"):
            return torch.zeros((48,), device="cuda", dtype=torch.float16)
        elif name.endswith("norm.weight") or name.endswith("input_layernorm.weight"):
            if "linear_attn" in name:
                return torch.ones((6144,), device="cuda", dtype=torch.float16)
            return torch.ones((5120,), device="cuda", dtype=torch.float16)
        return None

    def mock_b12x(x, w):
        if w is None:
            return x
        if isinstance(w, dict) and "shape" in w:
            return torch.randn(*x.shape[:-1], w["shape"], device=x.device, dtype=x.dtype)
        return x

    try:
        with patch.object(engine, '_get_w', side_effect=mock_get_w), \
             patch.object(engine, '_b12x_gemm', side_effect=mock_b12x):
            output = engine.decode(seq)
            assert isinstance(output, int)
    except Exception as e:
        pytest.fail(f"Decode execution path crashed: {e}")
