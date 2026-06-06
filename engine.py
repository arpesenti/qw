import os
import torch
import instanttensor as it
from typing import Optional, Literal

class QwEngine:
    """
    Core Inference Engine for Qwen3.6 (27B Dense / 35B MoE).
    Optimized for Blackwell SM12x NVFP4 via b12x kernels, featuring
    Gated DeltaNet linear attention, NVFP4/FP8 Paged KV Caching, 
    and Multi-Token Prediction (MTP).
    """
    def __init__(
        self, 
        model_dir: str, 
        kv_cache_dtype: Literal["fp8", "nvfp4"] = "nvfp4",
        max_context_length: int = 1_000_000,
        enable_mtp: bool = True
    ):
        self.model_dir = model_dir
        self.kv_cache_dtype = kv_cache_dtype
        self.max_context_length = max_context_length
        self.enable_mtp = enable_mtp
        
        # Engine State
        self.cache_manager = None  # Holds both DeltaNet states and Paged KV cache
        self.weights = {}
        
    def load(self):
        """
        Phase 1: Ultra-fast weight loading via InstantTensor & b12x repacking.
        Streams weights via Direct I/O (GDS) directly into GPU memory.
        """
        print(f"Initializing QwEngine with checkpoint: {self.model_dir}")
        safetensors_path = os.path.join(self.model_dir, "model.safetensors")
        
        if not os.path.exists(safetensors_path):
            raise FileNotFoundError(f"Could not find model.safetensors at {safetensors_path}")

        print("Starting InstantTensor direct-I/O stream...")
        
        # We process layer-by-layer to keep CPU/GPU memory overhead near zero
        with it.safe_open(safetensors_path, framework="pt", device="cuda") as f:
            keys = f.keys()
            print(f"Discovered {len(keys)} tensors in checkpoint.")
            
            # Example: Load and repack just the first layer's dense projection to test the flow
            # In the full implementation, we will loop over all 64 layers
            out_proj_packed_key = "model.language_model.layers.0.linear_attn.out_proj.weight_packed"
            out_proj_scale_key = "model.language_model.layers.0.linear_attn.out_proj.weight_scale"
            
            if out_proj_packed_key in keys:
                print(f"Streaming {out_proj_packed_key} directly to GPU...")
                packed_tensor = f.get_tensor(out_proj_packed_key)
                scale_tensor = f.get_tensor(out_proj_scale_key)
                
                # Send to b12x repacker
                repacked_weight = self._repack_for_b12x({
                    "weight_packed": packed_tensor,
                    "weight_scale": scale_tensor
                })
                
                # Store in our persistent weights dictionary
                self.weights["layer_0_out_proj"] = repacked_weight
                print("Successfully repacked Layer 0 out_proj for b12x.")
            
        print("Weight loading phase complete.")
        
    def _repack_for_b12x(self, tensor_dict: dict):
        """
        Re-aligns the Unsloth NVFP4 `weight_packed` and `weight_scale`
        tensors into the strict CuTe tile layouts expected by the b12x kernels.
        """
        packed = tensor_dict["weight_packed"]
        scale = tensor_dict["weight_scale"]
        
        # For SM120 b12x NVFP4 kernels, the layout expects specific 32x32 interleaved tiles.
        # As a placeholder before linking the C++ library, we simply ensure they are contiguous
        # and on the correct device.
        repacked = {
            "packed": packed.contiguous(),
            "scale": scale.contiguous()
        }
        return repacked

    def prefill(self, input_ids: torch.Tensor):
        """
        Executes chunked prefill for massive prompts (up to 1M tokens) 
        to prevent activation VRAM blowup.
        """
        pass

    def decode(self):
        """
        Executes the continuous-batching token-by-token decode loop, 
        including the MTP speculative verification pass.
        """
        pass

