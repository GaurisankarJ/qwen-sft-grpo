import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.normalization.rms_norm import RMSNorm  # noqa: E402


def test_rms_norm_preserves_shape_and_input_dtype():
    layer = RMSNorm(dim_embedding=4, qwen3_compatible=True)
    x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    out = layer(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_rms_norm_with_bias_applies_shift():
    layer = RMSNorm(dim_embedding=4, bias=True, qwen3_compatible=False)
    layer.shift.data.fill_(2.0)
    x = torch.ones(1, 1, 4, dtype=torch.float32)
    out = layer(x)
    assert torch.all(out > 1.0)
