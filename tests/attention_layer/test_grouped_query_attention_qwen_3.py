import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.attention_layer.grouped_query_attention_qwen_3 import (  # noqa: E402
    GroupedQueryAttention_Qwen_3,
)
from qwen3.positional_encoding.rope import compute_rope_params  # noqa: E402


def test_grouped_query_attention_forward_without_cache():
    att = GroupedQueryAttention_Qwen_3(
        d_in=8,
        num_heads=2,
        dim_head=4,
        num_kv_groups=1,
        qk_norm=False,
        dtype=torch.float32,
    )
    x = torch.randn(1, 3, 8)
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)[None, None, :, :]
    cos, sin = compute_rope_params(dim_head=4, context_length=16)
    out, cache = att(x=x, mask=mask, cos=cos, sin=sin)
    assert out.shape == x.shape
    assert isinstance(cache, tuple)


def test_grouped_query_attention_forward_with_cache_appends_tokens():
    att = GroupedQueryAttention_Qwen_3(
        d_in=8,
        num_heads=2,
        dim_head=4,
        num_kv_groups=1,
        qk_norm=True,
        dtype=torch.float32,
    )
    x = torch.randn(1, 2, 8)
    # For cached decoding, keys include previous tokens: total length = prev_len + current_len.
    mask = torch.zeros(1, 1, 2, 3, dtype=torch.bool)
    cos, sin = compute_rope_params(dim_head=4, context_length=16)
    prev_k = torch.randn(1, 1, 1, 4)
    prev_v = torch.randn(1, 1, 1, 4)
    _, next_cache = att(x=x, mask=mask, cos=cos, sin=sin, start_pos=1, cache=(prev_k, prev_v))
    assert next_cache[0].shape[2] == 3
    assert next_cache[1].shape[2] == 3
