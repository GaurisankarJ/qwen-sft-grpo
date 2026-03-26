import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import reinforcement_learning.grpo as grpo_module  # noqa: E402


class DummyGenerator:
    class Tokenizer:
        eos_token = "<eos>"

    def __init__(self):
        self.tokenizer = self.Tokenizer()


class TinyPolicy(nn.Module):
    def __init__(self, vocab_size: int = 16):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.vocab_size = vocab_size

    def reset_kv_cache(self):
        return None

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = idx.shape
        logits = torch.zeros(
            batch_size,
            seq_len,
            self.vocab_size,
            dtype=torch.float32,
            device=idx.device,
        )
        logits[..., 1] = self.bias
        return logits


def make_grpo() -> grpo_module.GRPO:
    return grpo_module.GRPO(generator=DummyGenerator(), device=torch.device("cpu"))


def test_calculate_sequence_sum_log_probs_returns_zero_for_no_generated_tokens():
    grpo = make_grpo()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    logits = torch.zeros(3, 8)
    observed = grpo.calculate_sequence_sum_log_probs(prompt_len=3, idx=idx, logits=logits)
    assert observed.item() == pytest.approx(0.0)


def test_calculate_loss_stats_rejects_non_positive_clip_epsilon():
    grpo = make_grpo()
    model = TinyPolicy()
    with pytest.raises(ValueError, match="Clip epsilon must be greater than 0"):
        grpo.calculate_loss_stats(
            model=model,
            old_model=model,
            ref_model=None,
            prompt="p",
            gold_response="g",
            num_rollouts=2,
            clip_epsilon=0.0,
        )


def test_calculate_loss_stats_skip_zero_advantage_returns_zero_loss(monkeypatch):
    grpo = make_grpo()
    model = TinyPolicy()

    def fake_sample_response(*args, **kwargs):
        input_idx = torch.tensor([[1, 2]], dtype=torch.long)
        output_idx = torch.tensor([[1, 2]], dtype=torch.long)
        return input_idx, output_idx, "assistant response"

    monkeypatch.setattr(grpo, "sample_response", fake_sample_response)
    monkeypatch.setattr(grpo_module, "compute_score", lambda **kwargs: (1.0, "ok"))

    stats = grpo.calculate_loss_stats(
        model=model,
        old_model=model,
        ref_model=None,
        prompt="prompt",
        gold_response="gold",
        num_rollouts=2,
        skip_zero_advantage=True,
    )

    assert stats["total_loss"] == pytest.approx(0.0)
    assert stats["policy_gradient_loss"] == pytest.approx(0.0)
    assert stats["clipped_policy_gradient_loss"] == pytest.approx(0.0)
    assert stats["advantages"] == pytest.approx([0.0, 0.0], abs=1e-6)


def test_calculate_loss_stats_clamps_large_log_ratio_to_finite_loss(monkeypatch):
    grpo = make_grpo()
    model = TinyPolicy()
    old_model = TinyPolicy()

    def fake_sample_response(*args, **kwargs):
        input_idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
        output_idx = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        return input_idx, output_idx, "assistant response"

    monkeypatch.setattr(grpo, "sample_response", fake_sample_response)
    monkeypatch.setattr(grpo_module, "compute_score", lambda **kwargs: (1.0, "ok"))

    log_prob_values = iter(
        [
            torch.tensor(0.0),
            torch.tensor(0.0),
            torch.tensor(10_000.0),
            torch.tensor(-10_000.0),
        ]
    )

    def fake_sum_log_probs(*args, **kwargs):
        return next(log_prob_values)

    monkeypatch.setattr(grpo, "calculate_sequence_sum_log_probs", fake_sum_log_probs)

    stats = grpo.calculate_loss_stats(
        model=model,
        old_model=old_model,
        ref_model=None,
        prompt="prompt",
        gold_response="gold",
        num_rollouts=2,
        clip_epsilon=0.2,
    )

    assert torch.isfinite(stats["total_loss_tensor"]).item()
    assert stats["total_loss"] == pytest.approx(stats["clipped_policy_gradient_loss"])
