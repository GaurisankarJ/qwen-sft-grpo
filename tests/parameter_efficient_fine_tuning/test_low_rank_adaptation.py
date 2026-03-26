import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from parameter_efficient_fine_tuning.low_rank_adaptation import (  # noqa: E402
    LinearWithLoRA,
    LoRALayer,
    replace_linear_with_lora,
)


def test_lora_layer_forward_returns_expected_shape():
    layer = LoRALayer(
        in_dim=4,
        out_dim=3,
        rank=2,
        alpha=1.0,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    x = torch.randn(5, 4)
    out = layer(x)
    assert out.shape == (5, 3)


def test_linear_with_lora_adds_residual_path():
    base = nn.Linear(4, 3, bias=False)
    wrapped = LinearWithLoRA(base, rank=2, alpha=1.0)
    x = torch.randn(2, 4)
    out = wrapped(x)
    assert out.shape == (2, 3)


def test_replace_linear_with_lora_recursively_wraps_linear_layers():
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Sequential(nn.Linear(4, 2)))
    replace_linear_with_lora(model, rank=2, alpha=1.0)
    assert isinstance(model[0], LinearWithLoRA)
    assert isinstance(model[2][0], LinearWithLoRA)
