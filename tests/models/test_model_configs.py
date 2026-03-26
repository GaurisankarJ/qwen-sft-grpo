import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.utils import get_qwen3_config  # noqa: E402


@pytest.mark.parametrize("size", ["0.6B", "1.7B", "4B", "8B", "14B", "32B"])
def test_get_qwen3_config_returns_expected_keys(size):
    cfg = get_qwen3_config(size)
    for key in [
        "vocab_size",
        "context_length",
        "dim_embedding",
        "num_heads",
        "num_layers",
        "dim_hidden",
        "dim_head",
        "qk_norm",
        "num_kv_groups",
        "rope_base",
        "dtype",
    ]:
        assert key in cfg
    assert cfg["dtype"] == torch.bfloat16


def test_get_qwen3_config_rejects_unknown_size():
    with pytest.raises(ValueError, match="not supported"):
        get_qwen3_config("tiny")
