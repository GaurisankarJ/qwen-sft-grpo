import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen3.kv_cache.kv_cache import KVCache  # noqa: E402


def test_kv_cache_get_update_and_reset():
    cache = KVCache(num_layers=2)
    assert cache.get(0) is None

    value = (torch.ones(1, 1, 1, 2), torch.zeros(1, 1, 1, 2))
    cache.update(0, value)
    assert cache.get(0) is value
    assert cache.get_all()[0] is value

    cache.reset()
    assert cache.get_all() == [None, None]
