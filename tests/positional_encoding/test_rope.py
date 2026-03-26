import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.positional_encoding.rope import apply_rope, compute_rope_params  # noqa: E402


def test_compute_rope_params_returns_expected_shapes():
    cos, sin = compute_rope_params(dim_head=8, context_length=16)
    assert cos.shape == (16, 8)
    assert sin.shape == (16, 8)


def test_compute_rope_params_requires_even_dim():
    with pytest.raises(AssertionError, match="even"):
        compute_rope_params(dim_head=7)


def test_apply_rope_preserves_shape_and_dtype():
    cos, sin = compute_rope_params(dim_head=8, context_length=16)
    x = torch.randn(2, 4, 5, 8, dtype=torch.float32)
    out = apply_rope(x, cos, sin, offset=2)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
