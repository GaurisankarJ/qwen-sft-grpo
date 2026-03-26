import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reinforcement_learning.grpo_trainer import TrainerGRPO  # noqa: E402


class DummyGenerator:
    pass


def make_trainer() -> TrainerGRPO:
    model = nn.Linear(3, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return TrainerGRPO(
        model=model,
        optimizer=optimizer,
        generator=DummyGenerator(),
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(
    ("data", "num_rollouts", "inner_epochs", "message"),
    [
        ([], 2, 1, "Training data must not be empty"),
        ([{"prompt": "p", "response": "r"}], 1, 1, "Number of rollouts must be at least 2"),
        ([{"prompt": "p", "response": "r"}], 2, 0, "Inner epochs must be at least 1"),
    ],
)
def test_verify_training_parameters_rejects_invalid_inputs(
    data, num_rollouts, inner_epochs, message
):
    trainer = make_trainer()
    with pytest.raises(ValueError, match=message):
        trainer.verify_training_parameters(
            data=data,
            num_rollouts=num_rollouts,
            inner_epochs=inner_epochs,
            progress_update_freq=1,
            freq_logs=1,
        )


def test_create_metrics_dict_computes_expected_aggregates():
    trainer = make_trainer()
    trainer.current_step = 3
    trainer.total_steps = 10
    stats = {
        "total_loss_tensor": torch.tensor(1.5),
        "total_loss": 1.5,
        "policy_gradient_loss": 0.4,
        "clipped_policy_gradient_loss": 0.3,
        "kl_loss": 1.2,
        "rollout_rewards": [0.0, 1.0],
        "rollout_entropies": [1.5, 2.5],
        "advantages": [-1.0, 1.0],
        "samples": [
            {
                "response_text": "a",
                "reward": 0.0,
                "comment": "c",
                "log_prob": 0.0,
                "gen_length": 2,
                "input_idx": [[1]],
                "output_idx": [[1, 2, 3]],
            },
            {
                "response_text": "b",
                "reward": 1.0,
                "comment": "d",
                "log_prob": 0.0,
                "gen_length": 4,
                "input_idx": [[1]],
                "output_idx": [[1, 2, 3, 4, 5]],
            },
        ],
    }

    metrics = trainer.create_metrics_dict(stats=stats)
    assert metrics["step"] == 3
    assert metrics["total_steps"] == 10
    assert metrics["average_reward"] == pytest.approx(0.5)
    assert metrics["average_advantage"] == pytest.approx(0.0)
    assert metrics["standard_deviation_advantage"] == pytest.approx(1.0)
    assert metrics["average_entropy"] == pytest.approx(2.0)
    assert metrics["total_generated_tokens"] == 6
    assert metrics["average_generated_tokens"] == pytest.approx(3.0)
    assert metrics["total_loss"] == pytest.approx(1.5)


def test_train_smoke_runs_and_passes_skip_zero_advantage(monkeypatch):
    trainer = make_trainer()
    calls = {"skip_zero_advantage": [], "checkpoints": [], "logs": 0}

    def fake_calculate_loss_stats(*args, **kwargs):
        calls["skip_zero_advantage"].append(kwargs["skip_zero_advantage"])
        loss = trainer.model.weight.sum() * 0.0 + torch.tensor(1.0)
        return {
            "total_loss_tensor": loss,
            "total_loss": float(loss.item()),
            "policy_gradient_loss": 1.0,
            "clipped_policy_gradient_loss": 1.0,
            "kl_loss": 0.0,
            "rollout_rewards": [0.5, 0.5],
            "rollout_entropies": [1.0, 1.0],
            "advantages": [0.0, 0.0],
            "samples": [
                {
                    "response_text": "x",
                    "reward": 0.5,
                    "comment": "ok",
                    "log_prob": 0.0,
                    "gen_length": 1,
                    "input_idx": [[1]],
                    "output_idx": [[1, 2]],
                },
                {
                    "response_text": "y",
                    "reward": 0.5,
                    "comment": "ok",
                    "log_prob": 0.0,
                    "gen_length": 1,
                    "input_idx": [[1]],
                    "output_idx": [[1, 3]],
                },
            ],
        }

    monkeypatch.setattr(trainer.grpo, "calculate_loss_stats", fake_calculate_loss_stats)
    monkeypatch.setattr(
        trainer,
        "save_checkpoint",
        lambda model_name, step_idx, meta_data=None, suffix=None: calls["checkpoints"].append(
            {"model_name": model_name, "step_idx": step_idx, "suffix": suffix}
        )
        or "checkpoint.pt",
    )
    monkeypatch.setattr(
        trainer,
        "save_csv_logs_metrics",
        lambda model_name, data: calls.__setitem__("logs", calls["logs"] + 1),
    )

    data = [{"prompt": "prompt", "response": "gold"}]
    trainer.train(
        data=data,
        steps=1,
        num_rollouts=2,
        inner_epochs=1,
        max_token_length=4,
        skip_zero_advantage=True,
        freq_logs=1,
        freq_checkpoint=1,
        model_name="test_model",
        print_metrics=False,
    )

    assert calls["skip_zero_advantage"] == [True]
    assert calls["logs"] == 1
    assert len(calls["checkpoints"]) == 2
    assert calls["checkpoints"][0]["suffix"] is None
    assert calls["checkpoints"][1]["suffix"] == "final"


def test_train_rejects_non_positive_clip_epsilon():
    trainer = make_trainer()
    with pytest.raises(ValueError, match="Clip epsilon must be greater than 0"):
        trainer.train(
            data=[{"prompt": "prompt", "response": "gold"}],
            steps=1,
            num_rollouts=2,
            inner_epochs=1,
            max_token_length=4,
            clip_epsilon=0.0,
        )
