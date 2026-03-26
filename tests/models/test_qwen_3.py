import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.kv_cache.kv_cache import KVCache  # noqa: E402
from qwen3.qwen_3 import Qwen_3_Model  # noqa: E402


def _tiny_model():
    return Qwen_3_Model(
        vocab_size=32,
        dim_embedding=8,
        num_layers=2,
        num_heads=2,
        dim_head=4,
        num_kv_groups=1,
        qk_norm=False,
        dim_hidden=16,
        rope_base=10000.0,
        context_length=32,
        dtype=torch.float32,
    )


def test_qwen3_forward_without_cache_shape():
    model = _tiny_model()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    logits = model(idx)
    assert logits.shape == (1, 3, 32)


def test_qwen3_forward_with_cache_updates_positions_and_cache():
    model = _tiny_model()
    cache = KVCache(num_layers=2)
    idx1 = torch.tensor([[1, 2]], dtype=torch.long)
    _ = model(idx1, cache=cache)
    assert model.current_pos == 2
    assert cache.get(0) is not None

    idx2 = torch.tensor([[3]], dtype=torch.long)
    logits2 = model(idx2, cache=cache)
    assert logits2.shape == (1, 1, 32)
    assert model.current_pos == 3

    model.reset_kv_cache()
    assert model.current_pos == 0
