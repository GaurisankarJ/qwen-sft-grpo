import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.feed_forward_layers.feed_forward_qwen_3 import FeedForward_Qwen_3  # noqa: E402


def test_feed_forward_qwen3_forward_shape():
    ff = FeedForward_Qwen_3(
        dim_embedding=8,
        dim_hidden=16,
        dtype=torch.float32,
    )
    x = torch.randn(2, 3, 8)
    out = ff(x)
    assert out.shape == x.shape
