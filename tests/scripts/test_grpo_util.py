import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import grpo_util as grpo_util_mod  # noqa: E402


DEFAULTS = {
    "steps": 1,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "max_token_length": 512,
    "num_rollouts": 2,
    "inner_epochs": 2,
    "temperature": 0.9,
    "top_k": 50,
    "top_p": 0.9,
    "freq_checkpoint": None,
    "freq_logs": 1,
    "grad_clip": 1.0,
    "progress_update_freq": 1,
    "print_metrics": True,
    "clip_epsilon": 10,
    "kl_coefficient": 0.001,
    "skip_zero_advantage": False,
    "lora": False,
    "lora_alpha": 16,
    "lora_rank": 16,
    "wandb": False,
    "wandb_project": "grpo",
    "wandb_run_name": "grpo_train_001",
    "wandb_entity": "omega",
    "wandb_tags": ["grpo"],
    "wandb_artifacts": False,
    "watch_model": False,
    "seed": 42,
    "model_name": "qwen_3_0.6b",
    "model_size": "0.6B",
    "model_type": "base",
    "tokenizer_name": "qwen_3_base_tokenizer.json",
    "checkpoint_name": "qwen3_0.6b_base",
    "apply_chat_template": False,
    "add_generation_prompt": False,
    "add_thinking": False,
    "dataset_file_name": "train.parquet",
}


def parse_cli(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    return grpo_util_mod.parse_args(DEFAULTS)


def test_parse_args_defaults(monkeypatch):
    args = parse_cli(monkeypatch, [])
    assert args.steps == 1
    assert args.learning_rate == 1e-5
    assert args.freq_checkpoint is None
    assert args.wandb is False
    assert args.wandb_tags == ["grpo"]
    assert args.model_name == "qwen_3_0.6b"
    assert args.dataset_file_name == "train.parquet"


@pytest.mark.parametrize(
    ("flag", "attr"),
    [
        ("print_metrics", "print_metrics"),
        ("skip_zero_advantage", "skip_zero_advantage"),
        ("lora", "lora"),
        ("wandb", "wandb"),
        ("wandb_artifacts", "wandb_artifacts"),
        ("watch_model", "watch_model"),
        ("apply_chat_template", "apply_chat_template"),
        ("add_generation_prompt", "add_generation_prompt"),
        ("add_thinking", "add_thinking"),
    ],
)
def test_parse_args_boolean_optional_toggles(monkeypatch, flag, attr):
    args_true = parse_cli(monkeypatch, [f"--{flag}"])
    assert getattr(args_true, attr) is True

    args_false = parse_cli(monkeypatch, [f"--no-{flag}"])
    assert getattr(args_false, attr) is False


def test_parse_args_freq_checkpoint_accepts_int_and_none(monkeypatch):
    args_int = parse_cli(monkeypatch, ["--freq_checkpoint", "12"])
    assert args_int.freq_checkpoint == 12

    args_none = parse_cli(monkeypatch, ["--freq_checkpoint", "none"])
    assert args_none.freq_checkpoint is None


def test_parse_args_overrides_scalar_and_list_values(monkeypatch):
    args = parse_cli(
        monkeypatch,
        [
            "--steps",
            "5",
            "--learning_rate",
            "2e-5",
            "--weight_decay",
            "0.02",
            "--num_rollouts",
            "4",
            "--wandb_tags",
            "exp",
            "grpo",
            "--model_name",
            "qwen_custom",
            "--dataset_file_name",
            "train_small.parquet",
        ],
    )
    assert args.steps == 5
    assert args.learning_rate == 2e-5
    assert args.weight_decay == 0.02
    assert args.num_rollouts == 4
    assert args.wandb_tags == ["exp", "grpo"]
    assert args.model_name == "qwen_custom"
    assert args.dataset_file_name == "train_small.parquet"


def test_load_model_training_without_checkpoint(monkeypatch):
    class FakeModel:
        def __init__(self, **_kwargs):
            self.loaded_state = None

        def to(self, _device):
            return self

        def load_state_dict(self, state):
            self.loaded_state = state

    monkeypatch.setattr(grpo_util_mod, "get_qwen3_config", lambda _size: {"n": 1})
    monkeypatch.setattr(grpo_util_mod, "Qwen_3_Model", FakeModel)

    model, config = grpo_util_mod.load_model_training(
        model_size="0.6B", checkpoint_name="", device="cpu"
    )

    assert isinstance(model, FakeModel)
    assert config == {"n": 1}
    assert model.loaded_state is None


def test_load_model_training_raises_for_missing_checkpoint(monkeypatch):
    class FakeModel:
        def __init__(self, **_kwargs):
            pass

        def to(self, _device):
            return self

    monkeypatch.setattr(grpo_util_mod, "get_qwen3_config", lambda _size: {"n": 1})
    monkeypatch.setattr(grpo_util_mod, "Qwen_3_Model", FakeModel)
    monkeypatch.setattr(grpo_util_mod.Path, "exists", lambda _path: False)

    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        grpo_util_mod.load_model_training(
            model_size="0.6B", checkpoint_name="missing_ckpt", device="cpu"
        )


def test_load_model_training_reads_model_state_dict_key(monkeypatch):
    class FakeModel:
        def __init__(self, **_kwargs):
            self.loaded_state = None

        def to(self, _device):
            return self

        def load_state_dict(self, state):
            self.loaded_state = state

    fake_model = FakeModel()
    monkeypatch.setattr(grpo_util_mod, "get_qwen3_config", lambda _size: {"n": 1})
    monkeypatch.setattr(grpo_util_mod, "Qwen_3_Model", lambda **_kwargs: fake_model)
    monkeypatch.setattr(grpo_util_mod.Path, "exists", lambda _path: True)
    monkeypatch.setattr(
        grpo_util_mod.torch,
        "load",
        lambda _path, map_location=None: {"model_state_dict": {"k": 7}},
    )

    model, _ = grpo_util_mod.load_model_training(
        model_size="0.6B", checkpoint_name="exists", device="cpu"
    )

    assert model is fake_model
    assert fake_model.loaded_state == {"k": 7}


def test_load_model_training_reads_raw_state_dict(monkeypatch):
    class FakeModel:
        def __init__(self, **_kwargs):
            self.loaded_state = None

        def to(self, _device):
            return self

        def load_state_dict(self, state):
            self.loaded_state = state

    fake_model = FakeModel()
    monkeypatch.setattr(grpo_util_mod, "get_qwen3_config", lambda _size: {"n": 1})
    monkeypatch.setattr(grpo_util_mod, "Qwen_3_Model", lambda **_kwargs: fake_model)
    monkeypatch.setattr(grpo_util_mod.Path, "exists", lambda _path: True)
    monkeypatch.setattr(
        grpo_util_mod.torch,
        "load",
        lambda _path, map_location=None: {"weights": 123},
    )

    grpo_util_mod.load_model_training(
        model_size="0.6B", checkpoint_name="exists", device="cpu"
    )
    assert fake_model.loaded_state == {"weights": 123}
