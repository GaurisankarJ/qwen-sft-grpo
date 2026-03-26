import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import utils as utils_mod  # noqa: E402


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2, bias=False)
        self.register_buffer("buf", torch.ones(3))
        self.extra = nn.Parameter(torch.ones(2), requires_grad=False)


def test_get_device_prefers_mps_then_cuda_then_cpu(monkeypatch):
    monkeypatch.setattr(utils_mod.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(utils_mod.torch.cuda, "is_available", lambda: True)
    assert utils_mod.get_device().type == "mps"

    monkeypatch.setattr(utils_mod.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(utils_mod.torch.cuda, "is_available", lambda: True)
    assert utils_mod.get_device().type == "cuda"

    monkeypatch.setattr(utils_mod.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(utils_mod.torch.cuda, "is_available", lambda: False)
    assert utils_mod.get_device().type == "cpu"


def test_count_parameters_counts_only_trainable():
    model = TinyModel()
    assert utils_mod.count_parameters(model) == model.linear.weight.numel()


def test_calculate_model_memory_size_uses_dtype_element_size():
    model = TinyModel()
    fp32 = utils_mod.calculate_model_memory_size(model, input_dtype=torch.float32)
    bf16 = utils_mod.calculate_model_memory_size(model, input_dtype=torch.bfloat16)
    assert fp32 > bf16
    assert fp32 > 0


def test_print_generate_stats_warns_on_device_mismatch(monkeypatch):
    class FakeBackend:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def synchronize():
            return None

        @staticmethod
        def max_memory_allocated():
            return 1024

        @staticmethod
        def reset_peak_memory_stats():
            return None

    monkeypatch.setattr(utils_mod.torch, "cuda", FakeBackend)
    monkeypatch.setattr(utils_mod.torch, "xpu", FakeBackend)

    with pytest.warns(UserWarning):
        utils_mod.print_generate_stats(
            output_token_ids=torch.tensor([1, 2, 3], device="cpu"),
            start_time=0.0,
            end_time=1.0,
        )
