#!/usr/bin/env python3
import argparse
import sys
import os

# Add src/ to path so we can import the qw package
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)

from qw.engine import QwEngine
from qw.tokenizer import QwTokenizer


def main():
    parser = argparse.ArgumentParser(
        description="QwEngine Interactive CLI (inspired by llama-cli)"
    )
    parser.add_argument(
        "-m", "--model", type=str, required=True, help="Path to the model directory"
    )
    parser.add_argument(
        "-s",
        "--system",
        type=str,
        default="You are a helpful assistant.",
        help="System prompt",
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
        "--skip-weights",
        action="store_true",
        help="Skip loading 26GB weights for fast scaffolding UI testing",
    )

    args = parser.parse_args()

    print(f"Loading QwEngine from: {args.model}")
    tokenizer = QwTokenizer(model_dir=args.model)
    engine = QwEngine(
        model_dir=args.model,
        kv_cache_dtype=args.kv_dtype,
        gpu_memory_max_gb=args.gpu_memory_gb,
        enable_mtp=True,
        skip_weight_load=args.skip_weights,
    )

    print("\n" + "=" * 50)
    print("Welcome to QwEngine Interactive CLI!")
    print("System Prompt: " + args.system)
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 50 + "\n")

    messages = [{"role": "system", "content": args.system}]

    req_counter = 0

    while True:
        try:
            # Green prompt for User
            user_input = input("\n\033[92mUser:\033[0m ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if user_input.strip().lower() in ["exit", "quit"]:
            break

        if not user_input.strip():
            continue

        messages.append({"role": "user", "content": user_input})

        # Apply Chat Template
        prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        input_ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0).tolist()

        req_id = f"cli_{req_counter}"
        req_counter += 1

        # Yellow prompt for Assistant
        print("\033[93mAssistant:\033[0m ", end="", flush=True)

        # Generate
        outputs = engine.generate(
            {req_id: input_ids}, eos_token_id=tokenizer.eos_token_id
        )

        generated_ids = outputs[req_id]
        response_text = tokenizer.decode(generated_ids)

        # In a scaffold mode, it's just generating dummy tokens like 99,
        # so the output text might be gibberish or empty until the C++ weights execute properly.
        print(response_text)

        messages.append({"role": "assistant", "content": response_text})


if __name__ == "__main__":
    main()
