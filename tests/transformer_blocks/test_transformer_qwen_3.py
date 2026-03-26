import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.positional_encoding.rope import compute_rope_params  # noqa: E402
from qwen3.transformer_blocks.transformer_qwen_3 import TransformerBlock_Qwen_3  # noqa: E402


def test_transformer_block_forward_returns_residual_and_cache():
    block = TransformerBlock_Qwen_3(
        dim_embedding=8,
        num_heads=2,
        dim_head=4,
        num_kv_groups=1,
        qk_norm=False,
        dim_hidden=16,
        dtype=torch.float32,
    )
    x = torch.randn(1, 3, 8)
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)[None, None, :, :]
    cos, sin = compute_rope_params(dim_head=4, context_length=16)
    out, cache = block(x, mask=mask, cos=cos, sin=sin)
    assert out.shape == x.shape
    assert isinstance(cache, tuple)
