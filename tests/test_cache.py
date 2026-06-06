import pytest
import torch
from qw.cache import HybridCache

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_hybrid_cache_allocation():
    cache = HybridCache(
        num_layers=4,
        num_attention_layers=2,
        hidden_size=64,
        head_dim=16,
        num_heads=4,
        max_batch_size=2,
        kv_cache_dtype="nvfp4",
        block_size=8,
        gpu_memory_utilization=0.9
    )
    
    assert cache.deltanet_states.shape == (2, 2, 4, 16, 16)
    assert cache.deltanet_states.dtype == torch.float32
    assert cache.k_cache.dtype == torch.uint8
    assert cache.k_cache.shape[1] == cache.max_blocks
    assert cache.k_cache.shape[2:] == (8, 4, 8) 
    assert cache.block_tables.shape == (2, cache.max_blocks)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_hybrid_cache_free_sequence():
    cache = HybridCache(
        num_layers=2,
        num_attention_layers=1,
        hidden_size=64,
        head_dim=16,
        num_heads=4,
        max_batch_size=2,
        kv_cache_dtype="fp8",
        block_size=8,
        gpu_memory_utilization=0.9
    )
    
    cache.block_tables[0, 0] = 1
    cache.deltanet_states[:, 0].fill_(1.0)
    
    cache.free_sequence(0)
    
    assert cache.block_tables[0, 0] == -1
    assert torch.all(cache.deltanet_states[:, 0] == 0)

from unittest.mock import patch

@patch("qw.cache.HybridCache._allocate_deltanet_states")
@patch("qw.cache.HybridCache._allocate_paged_kv_cache")
@patch("torch.cuda.mem_get_info")
@patch("torch.cuda.memory_allocated")
@patch("torch.cuda.memory_reserved")
def test_hybrid_cache_max_blocks_calculation(
    mock_reserved, mock_allocated, mock_mem_get_info, mock_alloc_paged, mock_alloc_delta
):
    # Total memory: 100 GB.
    # Utilization: 0.8.
    # Margin to leave free: 20 GB.
    # We pretend the system currently has:
    # 30 GB free at CUDA level
    # 40 GB allocated by PyTorch
    # 45 GB reserved by PyTorch
    # Actual free = 30 + (45 - 40) = 35 GB.
    # Remaining for KV = 35 GB - 20 GB (margin) = 15 GB.
    
    mock_mem_get_info.return_value = (30 * 1024**3, 100 * 1024**3)
    mock_allocated.return_value = 40 * 1024**3
    mock_reserved.return_value = 45 * 1024**3
    
    cache = HybridCache(
        num_layers=2,
        num_attention_layers=1,
        hidden_size=64,
        head_dim=16,
        num_heads=1,
        max_batch_size=2,
        kv_cache_dtype="fp8",
        block_size=1,
        gpu_memory_utilization=0.8
    )
    
    # bytes_per_block = 1 (attention layers) * 1 (block_size) * 1 (heads) * 16 (alloc_dim) * 2 (K+V) = 32
    # max_blocks = 15 GB // 32 bytes
    expected_blocks = (15 * 1024**3) // 32
    assert cache.max_blocks == expected_blocks

