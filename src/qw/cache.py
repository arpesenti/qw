import torch
from typing import Literal


class HybridCache:
    """
    Manages both the fixed-size recurrent states for DeltaNet (48 layers)
    and the Paged KV Cache for Softmax Attention (16 layers).
    """

    def __init__(
        self,
        num_layers: int = 64,
        num_attention_layers: int = 16,
        hidden_size: int = 5120,
        head_dim: int = 128,
        num_heads: int = 40,
        max_batch_size: int = 128,
        kv_cache_dtype: Literal["fp8", "nvfp4"] = "nvfp4",
        block_size: int = 16,
        gpu_memory_utilization: float = 0.8,
    ):
        self.num_layers = num_layers
        self.num_attention_layers = num_attention_layers
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads

        self.max_batch_size = max_batch_size
        self.block_size = block_size
        self.kv_cache_dtype = kv_cache_dtype
        self.gpu_memory_utilization = gpu_memory_utilization

        self._allocate_deltanet_states()  # Allocate the fixed static states first
        self.max_blocks = self._calculate_max_blocks()
        self._allocate_paged_kv_cache()

    def _calculate_max_blocks(self) -> int:
        """Dynamically calculates available KV cache blocks based on remaining VRAM."""
        free_memory, total_memory = torch.cuda.mem_get_info(0)
        
        # How much PyTorch has currently allocated for this process
        allocated = torch.cuda.memory_allocated(0)
        
        # PyTorch caching allocator might hold reserved memory not in 'allocated'
        reserved = torch.cuda.memory_reserved(0)
        
        # The true free memory currently available to this process without expanding beyond current limits
        actual_free = free_memory + (reserved - allocated)
        
        # We need to leave a margin of total_memory * (1 - utilization) free
        # for activations during the forward pass and other memory overhead
        margin = int(total_memory * (1.0 - self.gpu_memory_utilization))
        
        remaining_for_kv = actual_free - margin

        if remaining_for_kv <= 0:
            raise ValueError(
                "Not enough GPU memory for KV cache. Decrease gpu_memory_utilization or use smaller batch/model."
            )

        alloc_dim = (
            self.head_dim // 2 if self.kv_cache_dtype == "nvfp4" else self.head_dim
        )

        # Memory for 1 block of K and V
        bytes_per_block = (
            self.num_attention_layers * self.block_size * self.num_heads * alloc_dim * 2
        )

        max_blocks = int(remaining_for_kv // bytes_per_block)
        print(
            f"Dynamically allocated {max_blocks} blocks based on {self.gpu_memory_utilization * 100}% VRAM utilization."
        )
        return max_blocks

    def _allocate_deltanet_states(self):
        """
        Allocates the fixed-size state vector for the 48 linear attention layers.
        Regardless of context length, this memory footprint remains constant per sequence!
        """
        print("Allocating static DeltaNet recurrent states...")
        num_deltanet_layers = self.num_layers - self.num_attention_layers

        # In Qwen3.6, the linear state shape is typically [batch_size, num_heads, head_dim, head_dim]
        # We allocate this persistently in VRAM
        self.deltanet_states = torch.zeros(
            (
                num_deltanet_layers,
                self.max_batch_size,
                self.num_heads,
                self.head_dim,
                self.head_dim,
            ),
            dtype=torch.float32,  # State matrices are often kept in FP32 or FP16 for precision
            device="cuda",
        )

    def _allocate_paged_kv_cache(self):
        """
        Allocates the token-by-token Paged KV cache for the 16 softmax attention layers.
        Configures it to either FP8 or NVFP4 for maximum context length support.
        """
        print(
            f"Allocating Paged KV Cache in {self.kv_cache_dtype.upper()} precision..."
        )

        # We determine the exact PyTorch dtype to use
        if self.kv_cache_dtype == "fp8":
            torch_dtype = torch.float8_e4m3fn
        elif self.kv_cache_dtype == "nvfp4":
            # NVFP4 isn't a standard PyTorch dtype yet, so we allocate standard int8/uint8
            # bytes and the custom flash-sparse-attention kernel handles the casting logic
            torch_dtype = torch.uint8
        else:
            raise ValueError(f"Unsupported cache dtype: {self.kv_cache_dtype}")

        # Allocate memory for Keys and Values
        # Shape: [num_layers, max_blocks, block_size, num_heads, head_dim]
        # Since NVFP4 takes 0.5 bytes per parameter, we cut the head_dim allocation in half if nvfp4
        alloc_dim = (
            self.head_dim // 2 if self.kv_cache_dtype == "nvfp4" else self.head_dim
        )

        self.k_cache = torch.empty(
            (
                self.num_attention_layers,
                self.max_blocks,
                self.block_size,
                self.num_heads,
                alloc_dim,
            ),
            dtype=torch_dtype,
            device="cuda",
        )
        self.v_cache = torch.empty(
            (
                self.num_attention_layers,
                self.max_blocks,
                self.block_size,
                self.num_heads,
                alloc_dim,
            ),
            dtype=torch_dtype,
            device="cuda",
        )

        # A simple block table to track which blocks belong to which sequence
        self.block_tables = torch.full(
            (self.max_batch_size, self.max_blocks), -1, dtype=torch.int32, device="cuda"
        )

    def free_sequence(self, batch_idx: int):
        """
        Frees the memory blocks for a completed sequence, essential for Continuous Batching.
        """
        self.block_tables[batch_idx] = -1
        # DeltaNet state can simply be zeroed out
        self.deltanet_states[:, batch_idx].zero_()
