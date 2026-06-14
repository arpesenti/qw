import os
import uuid
import sys
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

# Add src/ to path so we can import the qw package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from qw.engine import QwEngine
from qw.tokenizer import QwTokenizer

app = FastAPI(title="QwEngine API (vLLM Compatible)")
engine: QwEngine = None
tokenizer: QwTokenizer = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 128
    temperature: Optional[float] = 0.7


@app.on_event("startup")
def startup_event():
    global engine, tokenizer

    # Normally these would be parsed via argparse if running as a script,
    # but for FastAPI uvicorn runner, we can grab them from env vars.
    model_dir = os.environ.get(
        "MODEL_DIR", "/home/armando/Models/unsloth/Qwen3.6-27B-NVFP4"
    )
    gpu_memory_gb = float(os.environ.get("GPU_MEMORY_GB", "80"))

    print(f"Starting QwEngine server with model: {model_dir}")
    tokenizer = QwTokenizer(model_dir=model_dir)

    # We initialize the actual engine here.
    # Note: For safe testing/scaffolding, skip_weight_load can be toggled via ENV
    skip_weights = os.environ.get("SKIP_WEIGHTS", "0") == "1"

    engine = QwEngine(
        model_dir=model_dir,
        kv_cache_dtype="nvfp4",
        gpu_memory_max_gb=gpu_memory_gb,
        enable_mtp=True,
        skip_weight_load=skip_weights,
    )
    print("QwEngine initialization complete. Server is ready!")


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    req_id = f"chatcmpl-{uuid.uuid4().hex}"

    # 1. Format using Hugging Face chat template
    messages_dicts = [{"role": m.role, "content": m.content} for m in request.messages]
    formatted_prompt = tokenizer.apply_chat_template(messages_dicts, tokenize=False)

    # 2. Encode to tokens
    input_ids = (
        tokenizer.encode(formatted_prompt, return_tensors="pt").squeeze(0).tolist()
    )

    # 3. Stream into the Continuous Batching Engine
    # (The engine batches these dynamically under the hood if multiple requests hit concurrently)
    outputs = engine.generate({req_id: input_ids}, eos_token_id=tokenizer.eos_token_id)

    # 4. Decode the generated tokens
    generated_ids = outputs[req_id]
    generated_text = tokenizer.decode(generated_ids)

    return {
        "id": req_id,
        "object": "chat.completion",
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": generated_text},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    import uvicorn

    # Use 0.0.0.0 to bind to all interfaces
    uvicorn.run(app, host="0.0.0.0", port=8000)
