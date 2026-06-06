import pytest
from unittest.mock import patch, MagicMock
from qw.engine import QwEngine
import torch

@patch("qw.engine.it.safe_open")
@patch("qw.engine.os.path.exists")
def test_engine_init_and_load(mock_exists, mock_safe_open):
    mock_exists.return_value = True
    
    mock_f = MagicMock()
    mock_f.keys.return_value = ["layer.weight", "layer2.weight_packed", "layer2.weight_scale"]
    
    def tensor_generator():
        yield "layer.weight", MagicMock(clone=lambda: "t1")
        yield "layer2.weight_packed", MagicMock(clone=lambda: MagicMock(contiguous=lambda: "t2"))
        yield "layer2.weight_scale", MagicMock(clone=lambda: MagicMock(contiguous=lambda: "t3"))
        
    mock_f.tensors.return_value = tensor_generator()
    mock_safe_open.return_value.__enter__.return_value = mock_f
    
    # Init engine and prevent true GPU allocation for tests without GPU
    with patch("qw.engine.HybridCache"):
        engine = QwEngine("dummy_dir", gpu_memory_utilization=0.1)
    
    assert "layer.weight" in engine.weights
    assert engine.weights["layer.weight"] == "t1"
