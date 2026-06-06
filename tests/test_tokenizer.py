import pytest
from unittest.mock import patch, MagicMock
import torch
from qw.tokenizer import QwTokenizer

@patch("qw.tokenizer.AutoTokenizer.from_pretrained")
def test_tokenizer_encode_decode(mock_from_pretrained):
    mock_hf_tokenizer = MagicMock()
    mock_hf_tokenizer.eos_token_id = 2
    mock_hf_tokenizer.pad_token_id = 3
    mock_hf_tokenizer.__len__.return_value = 100
    mock_hf_tokenizer.encode.return_value = torch.tensor([10, 20, 30])
    mock_hf_tokenizer.decode.return_value = "hello world"
    
    mock_from_pretrained.return_value = mock_hf_tokenizer
    
    tokenizer = QwTokenizer("dummy_dir")
    
    assert tokenizer.eos_token_id == 2
    assert tokenizer.vocab_size == 100
    
    encoded = tokenizer.encode("hello world")
    assert torch.equal(encoded, torch.tensor([10, 20, 30]))
    
    decoded = tokenizer.decode(encoded)
    assert decoded == "hello world"

@patch("qw.tokenizer.AutoTokenizer.from_pretrained")
def test_tokenizer_chat_template(mock_from_pretrained):
    mock_hf_tokenizer = MagicMock()
    mock_hf_tokenizer.eos_token_id = 2
    mock_hf_tokenizer.pad_token_id = 2
    mock_hf_tokenizer.apply_chat_template.return_value = torch.tensor([1, 2, 3])
    mock_from_pretrained.return_value = mock_hf_tokenizer
    
    tokenizer = QwTokenizer("dummy_dir")
    
    messages = [{"role": "user", "content": "hello"}]
    res = tokenizer.apply_chat_template(messages)
    
    assert torch.equal(res, torch.tensor([1, 2, 3]))
    mock_hf_tokenizer.apply_chat_template.assert_called_once_with(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
