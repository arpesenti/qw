#!/usr/bin/env python3
import argparse
import time
import torch
import os
import sys

# Add the src directory to the path so we can import qw
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from qw.engine import QwEngine
from qw.scheduler import Sequence


def print_table(results):
    print("\n| model | kv-cache | batch | prompt | gen | test | t/s | ms/tok |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        print(
            f"| {r['model']} | {r['kv_cache']} | {r['batch']} | {r['prompt']} | {r['gen']} | {r['test']} | {r['t_s']:.2f} | {r['ms_tok']:.2f} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="QwEngine Benchmark CLI (inspired by llama-bench)"
    )
    parser.add_argument(
        "-m", "--model", type=str, required=True, help="Path to the model directory"
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=int,
        nargs="+",
        default=[512],
        help="List of prompt token lengths",
    )
    parser.add_argument(
        "-n",
        "--gen",
        type=int,
        nargs="+",
        default=[128],
        help="List of generation token lengths",
    )
    parser.add_argument(
        "-b", "--batch", type=int, nargs="+", default=[1], help="List of batch sizes"
    )
    parser.add_argument(
        "--kv-dtype",
        type=str,
        default="nvfp4",
        choices=["fp8", "nvfp4"],
        help="KV cache dtype",
    )
    parser.add_argument(
        "--gpu-memory-gb", type=float, default=80, help="Total GPU memory budget for weights + cache (GiB)"
    )
    parser.add_argument(
        "--disable-mtp", action="store_true", help="Disable MTP Speculative Decode"
    )

    args = parser.parse_args()

    print(f"Loading QwEngine from: {args.model}")
    engine = QwEngine(
        model_dir=args.model,
        kv_cache_dtype=args.kv_dtype,
        gpu_memory_max_gb=args.gpu_memory_gb,
        enable_mtp=not args.disable_mtp,
    )

    model_name = os.path.basename(args.model.rstrip("/"))
    if not model_name:
        model_name = "unknown"

    results = []

    # Warmup
    print("\nWarming up...")
    dummy_seq = Sequence(request_id="warmup", prompt_tokens=[1] * 16)
    engine.prefill(dummy_seq)
    engine.decode(torch.empty(0, device="cuda"), 0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print("\nRunning benchmarks...")
    for b in args.batch:
        for p in args.prompt:
            # 1. Benchmark Prefill (Prompt Processing - pp)
            seqs = [
                Sequence(request_id=f"req_{i}", prompt_tokens=[1] * p) for i in range(b)
            ]

            t0 = time.perf_counter()
            for seq in seqs:
                engine.prefill(seq)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            pp_time = t1 - t0
            pp_tokens = p * b
            pp_t_s = pp_tokens / pp_time if pp_time > 0 else 0
            pp_ms_tok = (pp_time * 1000) / pp_tokens if pp_tokens > 0 else 0

            results.append(
                {
                    "model": model_name,
                    "kv_cache": args.kv_dtype,
                    "batch": b,
                    "prompt": p,
                    "gen": 0,
                    "test": "pp",
                    "t_s": pp_t_s,
                    "ms_tok": pp_ms_tok,
                }
            )

            for g in args.gen:
                # 2. Benchmark Decode (Token Generation - tg)
                t0 = time.perf_counter()
                for _ in range(g):
                    # We simulate processing the whole batch simultaneously.
                    # In a production kernel, decode() processes [batch_size, hidden_dim].
                    dummy_input = torch.empty((b, 5120), device="cuda")
                    engine.decode(dummy_input, 0)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()

                tg_time = t1 - t0
                tg_tokens = g * b  # Total tokens generated across the batch
                tg_t_s = tg_tokens / tg_time if tg_time > 0 else 0
                tg_ms_tok = (tg_time * 1000) / tg_tokens if tg_tokens > 0 else 0

                results.append(
                    {
                        "model": model_name,
                        "kv_cache": args.kv_dtype,
                        "batch": b,
                        "prompt": p,
                        "gen": g,
                        "test": "tg",
                        "t_s": tg_t_s,
                        "ms_tok": tg_ms_tok,
                    }
                )

    print_table(results)


if __name__ == "__main__":
    main()
