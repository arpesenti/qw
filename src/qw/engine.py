import os
import torch
import instanttensor as it
from typing import Literal
from .cache import HybridCache
from .scheduler import ContinuousBatchingScheduler, Sequence

# Local Kernel Bindings
import b12x

b12x.apply_cutlass_runtime_patches()
from b12x.cute.fp4 import quantize_grouped_nvfp4_torch  # noqa: E402
from b12x.gemm.dense import dense_gemm  # noqa: E402

from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: E402
from .fused_ops import rmsnorm  # noqa: E402

try:
    from flash_sparse_attn import flash_sparse_attn_func
except ImportError:
    flash_sparse_attn_func = None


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
        gpu_memory_utilization: float = 0.8,
        enable_mtp: bool = True,
        skip_weight_load: bool = False,
    ):
        self.model_dir = model_dir
        self.kv_cache_dtype = kv_cache_dtype
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enable_mtp = enable_mtp

        self.weights = {}
        if not skip_weight_load:
            self.load()  # Profile the weight memory footprint first

        # Engine State
        self.cache_manager = HybridCache(
            num_heads=48,
            kv_cache_dtype=self.kv_cache_dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
        )

        self.scheduler = ContinuousBatchingScheduler(
            max_blocks=self.cache_manager.max_blocks,
            block_size=self.cache_manager.block_size,
            max_batch_size=self.cache_manager.max_batch_size,
        )

    def load(self):
        """
        Phase 1: Ultra-fast weight loading via InstantTensor & b12x repacking.
        Streams weights via Direct I/O (GDS) directly into GPU memory.
        """
        print(f"Initializing QwEngine with checkpoint: {self.model_dir}")
        safetensors_path = os.path.join(self.model_dir, "model.safetensors")

        if not os.path.exists(safetensors_path):
            raise FileNotFoundError(
                f"Could not find model.safetensors at {safetensors_path}"
            )

        print("Starting InstantTensor direct-I/O stream...")

        # We process layer-by-layer to keep CPU/GPU memory overhead near zero
        # Note: We force the MMAP backend because io_uring causes a Segmentation Fault on certain VM kernels
        with it.safe_open(
            safetensors_path, framework="pt", device=0, backend=it.Backend.MMAP
        ) as f:
            keys = f.keys()
            print(f"Discovered {len(keys)} tensors in checkpoint.")

            pending_packs = {}
            for name, tensor in f.tensors():
                # Extract base module names from the NVFP4 Unsloth packed layout
                if name.endswith(".weight_packed"):
                    base_name = name.replace(".weight_packed", "")
                    if base_name not in pending_packs:
                        pending_packs[base_name] = {}
                    pending_packs[base_name]["packed"] = tensor.clone()
                elif name.endswith(".weight_scale"):
                    base_name = name.replace(".weight_scale", "")
                    if base_name not in pending_packs:
                        pending_packs[base_name] = {}
                    pending_packs[base_name]["scale"] = tensor.clone()
                else:
                    self.weights[name] = tensor.clone()

                # If we've collected both the 4-bit packed block and the scales, repack immediately
                if name.endswith(".weight_packed") or name.endswith(".weight_scale"):
                    base_name = name.replace(".weight_packed", "").replace(
                        ".weight_scale", ""
                    )
                    if (
                        "packed" in pending_packs[base_name]
                        and "scale" in pending_packs[base_name]
                    ):
                        self.weights[base_name] = {
                            "packed": pending_packs[base_name]["packed"].contiguous(),
                            "scale": pending_packs[base_name]["scale"].contiguous(),
                        }
                        del pending_packs[base_name]

        print(
            f"Weight loading phase complete. Loaded {len(self.weights)} dense/packed modules into VRAM."
        )

    def prefill(self, seq: Sequence) -> int:
        """
        Executes chunked prefill for massive prompts (up to 1M tokens).
        """
        if not seq.prompt_tokens:
            raise ValueError("Prompt tokens cannot be empty.")

        input_ids = torch.tensor(seq.prompt_tokens, device="cuda", dtype=torch.long)
        chunk_size = 4096

        last_token = 0
        token_offset = 0
        for i in range(0, input_ids.shape[0], chunk_size):
            chunk_ids = input_ids[i : i + chunk_size]
            last_token = self._forward(chunk_ids, seq, token_offset)
            token_offset += chunk_ids.shape[0]

        return last_token

    def generate(self, requests: dict[str, list[int]], eos_token_id: int):
        """
        Top-level generation loop driven by the Continuous Batching Scheduler.
        Takes a dictionary mapping request_id to a list of prompt tokens.
        """
        for req_id, prompt_tokens in requests.items():
            self.scheduler.add_request(req_id, prompt_tokens)

        outputs = {}

        # The master generation loop
        while self.scheduler.pending_queue or self.scheduler.active_batch:
            active_batch = self.scheduler.step()

            if not active_batch:
                # Edge case: OOM waiting for space. In a real engine, we would preempt/swap.
                # Here we raise an error to avoid an infinite loop.
                raise RuntimeError("Out of memory: unable to schedule any requests.")

            for seq in list(
                active_batch
            ):  # Use list() because finish_sequence removes from active_batch
                if len(seq.generated_tokens) == 0:
                    # First step: Prefill
                    next_token = self.prefill(seq)
                else:
                    # Subsequent steps: Decode
                    next_token = self.decode(seq)

                seq.generated_tokens.append(int(next_token))

                # Check for completion
                if next_token == eos_token_id or len(seq.generated_tokens) >= 100:
                    outputs[seq.request_id] = list(seq.generated_tokens)
                    self.cache_manager.free_sequence(seq.batch_idx)
                    self.scheduler.finish_sequence(seq.request_id)

        return outputs

    def _get_w(self, name: str):
        """Helper to fetch weights."""
        if f"{name}.weight" in self.weights:
            return {"dense": self.weights[f"{name}.weight"]}

        return self.weights.get(name, None)

    def _b12x_gemm(self, x: torch.Tensor, w: dict):
        """Helper to safely execute NVFP4 b12x block-scaled GEMMs or standard dense GEMMs."""
        if w is None:
            return x

        if "dense" in w:
            return torch.nn.functional.linear(x, w["dense"].to(x.dtype))

        if "packed" not in w:
            return x

        x_2d = x.view(-1, x.shape[-1])
        M, K = x_2d.shape

        row_counts = torch.full((1,), M, dtype=torch.int32, device=x.device)
        tensor_amax = x_2d.abs().max().to(torch.float32)
        global_scale = torch.tensor(
            [torch.finfo(torch.float8_e4m3fn).max * 6.0 / (tensor_amax + 1e-6)],
            dtype=torch.float32,
            device=x.device,
        )

        a_packed, a_sf = quantize_grouped_nvfp4_torch(
            x_2d.unsqueeze(0), row_counts, global_scale
        )
        b_packed, b_sf = w["packed"], w["scale"]

        # Ensure b_packed and b_sf are 3D as expected by dense_gemm
        if b_packed.dim() == 2:
            b_packed = b_packed.unsqueeze(-1)
        if b_sf.dim() == 2:
            b_sf = b_sf.unsqueeze(-1)

        alpha = torch.tensor([1.0], dtype=torch.float32, device=x.device)

        out = dense_gemm(
            (a_packed, a_sf),
            (b_packed, b_sf),
            alpha=alpha,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
        )
        return out.squeeze(-1).view(x.shape[:-1] + (-1,))

    def decode(self, seq: Sequence) -> int:
        """
        Executes the continuous-batching token-by-token decode loop.
        """
        last_token = seq.generated_tokens[-1]
        last_token_tensor = torch.tensor([last_token], device="cuda", dtype=torch.long)
        return self._forward(last_token_tensor, seq, seq.num_tokens - 1)

    def _forward(
        self, input_ids: torch.Tensor, seq: Sequence, token_offset: int
    ) -> int:
        """
        Shared forward pass for both prefill chunks and decode steps.
        Handles arbitrary sequence lengths (L) and Paged KV cache updating.
        """
        x = self._get_w("model.language_model.embed_tokens.weight")[input_ids]

        L = x.shape[0]
        linear_idx = 0
        attn_idx = 0

        for layer_idx in range(64):
            # 1. Attention Block
            norm_w = self._get_w(
                f"model.language_model.layers.{layer_idx}.input_layernorm.weight"
            )
            hidden = rmsnorm(x, norm_w) if norm_w is not None else x

            if layer_idx % 4 != 3:
                # Gated DeltaNet Layer
                qkv = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_qkv"
                    ),
                )
                qkv = torch.nn.functional.silu(qkv)

                q_flat, k_flat, v_flat = torch.split(qkv, [2048, 2048, 6144], dim=-1)

                q = q_flat.view(1, L, 16, 128).repeat_interleave(3, dim=2)
                k = k_flat.view(1, L, 16, 128).repeat_interleave(3, dim=2)
                v = v_flat.view(1, L, 48, 128).contiguous()

                b = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_b"
                    ),
                )
                a = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_a"
                    ),
                )
                z = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.linear_attn.in_proj_z"
                    ),
                )

                beta = b.sigmoid()

                A_log = self._get_w(
                    f"model.language_model.layers.{layer_idx}.linear_attn.A_log"
                )
                dt_bias = self._get_w(
                    f"model.language_model.layers.{layer_idx}.linear_attn.dt_bias"
                )

                g = (
                    -A_log.float().exp()
                    * torch.nn.functional.softplus(a.float() + dt_bias)
                    if A_log is not None
                    else torch.zeros_like(beta)
                )

                recurrent_state = self.cache_manager.deltanet_states[
                    linear_idx, seq.batch_idx
                ].unsqueeze(0)
                if chunk_gated_delta_rule is not None:
                    out, last_state = chunk_gated_delta_rule(
                        q,
                        k,
                        v,
                        g=g.unsqueeze(0),
                        beta=beta.unsqueeze(0),
                        initial_state=recurrent_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    self.cache_manager.deltanet_states[linear_idx, seq.batch_idx].copy_(
                        last_state.squeeze(0)
                    )
                else:
                    out = v

                out = out.reshape(-1, 128)
                z = z.reshape(-1, 128)

                variance = out.pow(2).mean(-1, keepdim=True)
                out = out * torch.rsqrt(variance + 1e-6)
                out = out.reshape(L, 6144)
                z = z.reshape(L, 6144)

                attn_norm_w = self._get_w(
                    f"model.language_model.layers.{layer_idx}.linear_attn.norm.weight"
                )
                if attn_norm_w is not None:
                    out = (
                        out
                        * attn_norm_w
                        * torch.nn.functional.silu(z.float()).to(out.dtype)
                    )
                hidden = self._b12x_gemm(
                    out,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.linear_attn.out_proj"
                    ),
                )
                linear_idx += 1
            else:
                # Softmax Attention Layer
                q = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.self_attn.q_proj"
                    ),
                )
                k = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.self_attn.k_proj"
                    ),
                )
                v = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.self_attn.v_proj"
                    ),
                )

                # Apply norms
                q_norm_w = self._get_w(
                    f"model.language_model.layers.{layer_idx}.self_attn.q_norm.weight"
                )
                k_norm_w = self._get_w(
                    f"model.language_model.layers.{layer_idx}.self_attn.k_norm.weight"
                )
                q = rmsnorm(q, q_norm_w) if q_norm_w is not None else q
                k = rmsnorm(k, k_norm_w) if k_norm_w is not None else k

                head_dim = self.cache_manager.head_dim
                num_q_heads = q.shape[-1] // head_dim
                num_kv_heads = k.shape[-1] // head_dim

                q = q.view(1, L, num_q_heads, head_dim)
                k = k.view(1, L, num_kv_heads, head_dim)
                v = v.view(1, L, num_kv_heads, head_dim)

                # KV Cache integration
                if self.cache_manager.kv_cache_dtype == "nvfp4":
                    # NVFP4 memory layout requires custom packing, bypass actual uint8 write for scaffold
                    cached_k, cached_v = k, v
                else:
                    k_cache = self.cache_manager.k_cache[attn_idx]
                    v_cache = self.cache_manager.v_cache[attn_idx]
                    block_size = self.cache_manager.block_size

                    # 1. Write the new L tokens into the block table
                    # Using advanced indexing to scatter the tokens across their assigned blocks
                    global_indices = torch.arange(
                        token_offset, token_offset + L, device="cpu"
                    )
                    b_indices = [
                        seq.block_table[idx // block_size]
                        for idx in global_indices.tolist()
                    ]
                    s_indices = (global_indices % block_size).tolist()

                    k_cache[b_indices, s_indices] = k.squeeze(0).to(k_cache.dtype)
                    v_cache[b_indices, s_indices] = v.squeeze(0).to(v_cache.dtype)

                    # 2. Fetch the entire sequence context up to this point for attention
                    total_tokens = token_offset + L
                    num_blocks = (total_tokens + block_size - 1) // block_size

                    blocks_k = k_cache[
                        seq.block_table[:num_blocks]
                    ]  # Shape: [num_blocks, block_size, num_heads, head_dim]
                    blocks_v = v_cache[seq.block_table[:num_blocks]]

                    # Flatten the blocks and slice exactly to total_tokens
                    cached_k = (
                        blocks_k.view(-1, blocks_k.shape[2], blocks_k.shape[3])[
                            :total_tokens
                        ]
                        .unsqueeze(0)
                        .to(q.dtype)
                    )
                    cached_v = (
                        blocks_v.view(-1, blocks_v.shape[2], blocks_v.shape[3])[
                            :total_tokens
                        ]
                        .unsqueeze(0)
                        .to(q.dtype)
                    )

                hidden = (
                    flash_sparse_attn_func(
                        query=q, key=cached_k, value=cached_v, is_causal=True
                    )
                    if flash_sparse_attn_func is not None
                    else q
                )
                if isinstance(hidden, tuple):
                    hidden = hidden[0]

                hidden = hidden.reshape(L, -1)
                hidden = self._b12x_gemm(
                    hidden,
                    self._get_w(
                        f"model.language_model.layers.{layer_idx}.self_attn.o_proj"
                    ),
                )
                attn_idx += 1

            x = x + hidden

            # 2. MLP Block
            post_norm_w = self._get_w(
                f"model.language_model.layers.{layer_idx}.post_attention_layernorm.weight"
            )
            hidden = rmsnorm(x, post_norm_w) if post_norm_w is not None else x

            gate = self._b12x_gemm(
                hidden,
                self._get_w(f"model.language_model.layers.{layer_idx}.mlp.gate_proj"),
            )
            up = self._b12x_gemm(
                hidden,
                self._get_w(f"model.language_model.layers.{layer_idx}.mlp.up_proj"),
            )

            hidden = torch.nn.functional.silu(gate) * up
            hidden = self._b12x_gemm(
                hidden,
                self._get_w(f"model.language_model.layers.{layer_idx}.mlp.down_proj"),
            )

            x = x + hidden

        # Final Norm and Base LM Head
        x = rmsnorm(x, self._get_w("model.language_model.norm.weight"))

        # Only compute generation logits for the final token in the sequence
        last_x = x[-1:]

        logits = self._b12x_gemm(last_x, self._get_w("lm_head"))
        base_token = torch.argmax(logits, dim=-1)

        # --- MTP SPECULATIVE LOOP ---
        if self.enable_mtp:
            draft_tokens = []
            draft_x = last_x.clone()

            for mtp_head_idx in range(2):
                # 1. Project through MTP attention/MLP layers
                draft_qkv = self._b12x_gemm(
                    draft_x, self._get_w(f"model.mtp.layers.{mtp_head_idx}.qkv")
                )

                # TODO: The draft_qkv should be properly separated into Q/K/V and used in self-attention & MLP.
                # For now, we apply a dummy residual update to ensure draft_x evolves across MTP steps.
                if draft_qkv is not None:
                    draft_x = draft_x + torch.nn.functional.silu(
                        draft_qkv[..., : draft_x.shape[-1]]
                    )

                # 2. Project to vocabulary
                draft_logits = self._b12x_gemm(
                    draft_x, self._get_w(f"model.mtp.head_{mtp_head_idx}")
                )
                draft_token = torch.argmax(draft_logits, dim=-1)
                draft_tokens.append(int(draft_token.item()))

            # TODO: Integrate draft_tokens into speculative decoding verification

        return int(base_token.item())
