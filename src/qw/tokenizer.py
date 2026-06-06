import torch
from transformers import AutoTokenizer


class QwTokenizer:
    """
    Lightweight wrapper around the Qwen3.6 tokenizer.
    Utilizes `transformers.AutoTokenizer` to load the underlying `tokenizer.json`.
    """

    def __init__(self, model_dir: str):
        self.model_dir = model_dir

        # Load the fast tokenizer directly from the local directory
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, use_fast=True
        )

        # Qwen-specific token configurations
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id or self.eos_token_id
        self.vocab_size = len(self.tokenizer)

    def encode(self, text: str, return_tensors: str = "pt") -> torch.Tensor | list[int]:
        """Encodes raw text into token IDs."""
        return self.tokenizer.encode(text, return_tensors=return_tensors)

    def decode(
        self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True
    ) -> str:
        """Decodes token IDs back into raw text."""
        # Convert tensor to list if necessary
        if isinstance(token_ids, torch.Tensor):
            if token_ids.dim() > 1:
                token_ids = token_ids.squeeze(0)
            token_ids = token_ids.tolist()

        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ):
        """
        Formats a list of chat messages into Qwen's specific prompt format using the
        embedded chat_template.jinja in the model directory.
        """
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            return_tensors="pt" if tokenize else None,
        )
