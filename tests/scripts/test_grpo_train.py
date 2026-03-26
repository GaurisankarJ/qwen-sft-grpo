import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import scripts.grpo_util as real_grpo_util

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _default_args(**overrides):
    args = {
        "steps": 2,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "max_token_length": 64,
        "num_rollouts": 2,
        "inner_epochs": 2,
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 0.9,
        "freq_checkpoint": 1,
        "freq_logs": 1,
        "grad_clip": 1.0,
        "progress_update_freq": 1,
        "print_metrics": True,
        "clip_epsilon": 10.0,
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
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.fixture
def run_grpo_train(monkeypatch):
    def _run(**arg_overrides):
        args = _default_args(**arg_overrides)
        calls = {
            "parse_args_calls": 0,
            "wandb_init_calls": 0,
            "wandb_log_calls": [],
            "wandb_summary_calls": [],
            "wandb_dataset_artifact_calls": [],
            "wandb_checkpoint_calls": [],
            "wandb_finish_calls": 0,
            "replace_lora_calls": 0,
            "trainer_train_calls": 0,
            "trainer_train_kwargs": None,
        }

        class FakeModel:
            def __init__(self):
                self._param = torch.nn.Parameter(torch.tensor(1.0))

            def parameters(self):
                return [self._param]

            def to(self, _device):
                return self

        class FakeTrainer:
            def __init__(self, model, optimizer, generator, device):
                calls["trainer_init"] = {
                    "model": model,
                    "optimizer": optimizer,
                    "generator": generator,
                    "device": device,
                }

            def train(self, **kwargs):
                calls["trainer_train_calls"] += 1
                calls["trainer_train_kwargs"] = kwargs
                step_cb = kwargs.get("step_callback")
                ckpt_cb = kwargs.get("checkpoint_callback")
                if step_cb is not None:
                    step_cb(
                        {
                            "train/global_step": 1,
                            "train/total_loss": 0.5,
                            "train/average_reward": 0.25,
                            "train/average_advantage": 0.0,
                        }
                    )
                if ckpt_cb is not None:
                    ckpt_cb(
                        "checkpoints/mock.pth",
                        {
                            "checkpoint/step": 1,
                            "checkpoint/total_steps": kwargs["steps"],
                        },
                    )

        class FakeWandbLogger:
            def __init__(self, enabled, project, run_name, entity, tags, config):
                calls["wandb_init_calls"] += 1
                calls["wandb_init_kwargs"] = {
                    "enabled": enabled,
                    "project": project,
                    "run_name": run_name,
                    "entity": entity,
                    "tags": tags,
                    "config": config,
                }

            def log(self, payload):
                calls["wandb_log_calls"].append(payload)

            def set_summary(self, key, value):
                calls["wandb_summary_calls"].append((key, value))

            def watch_model(self, model, log_freq):
                calls["wandb_watch"] = {"model": model, "log_freq": log_freq}

            def log_dataset_artifact(self, dataset_file_path, model_name, seed):
                calls["wandb_dataset_artifact_calls"].append(
                    {
                        "dataset_file_path": dataset_file_path,
                        "model_name": model_name,
                        "seed": seed,
                    }
                )

            def log_checkpoint(self, model_name, checkpoint_path, checkpoint_metrics):
                calls["wandb_checkpoint_calls"].append(
                    {
                        "model_name": model_name,
                        "checkpoint_path": checkpoint_path,
                        "checkpoint_metrics": checkpoint_metrics,
                    }
                )

            def finish(self):
                calls["wandb_finish_calls"] += 1

        class FakeGenerator:
            def __init__(self, **kwargs):
                calls["generator_init_kwargs"] = kwargs

        def fake_parse_args(_defaults):
            calls["parse_args_calls"] += 1
            return args

        def fake_load_model_training(model_size, checkpoint_name, device):
            calls["load_model_training"] = {
                "model_size": model_size,
                "checkpoint_name": checkpoint_name,
                "device": device,
            }
            return FakeModel(), {"num_layers": 2}

        def fake_build_wandb_config(parsed_args):
            return {"run_name": parsed_args.wandb_run_name}

        def fake_count_params(model):
            del model
            return 100, 10

        def fake_read_parquet(path, file_name):
            calls["read_parquet_args"] = {"path": str(path), "file_name": file_name}
            return [{"prompt": "p1", "response": "r1"}]

        def fake_format_input_musique(data):
            return data

        def fake_get_base_prompt(prompt):
            return f"BASE::{prompt}"

        def fake_replace_linear_with_lora(model, rank, alpha):
            del model
            calls["replace_lora_calls"] += 1
            calls["replace_lora_kwargs"] = {"rank": rank, "alpha": alpha}

        monkeypatch.setattr(real_grpo_util, "parse_args", fake_parse_args)
        monkeypatch.setattr(
            real_grpo_util, "load_model_training", fake_load_model_training
        )

        wandb_mod = types.ModuleType("wandb_grpo")
        wandb_mod.WandbLoggerGRPO = FakeWandbLogger
        wandb_mod.build_wandb_grpo_config = fake_build_wandb_config
        wandb_mod.count_params = fake_count_params

        data_mod = types.ModuleType("data_preprocessing")
        data_mod.read_parquet = fake_read_parquet
        data_mod.format_input_musique = fake_format_input_musique

        generate_mod = types.ModuleType("generate")
        generate_mod.Generator_Qwen_3 = FakeGenerator

        peft_mod = types.ModuleType("parameter_efficient_fine_tuning")
        peft_mod.replace_linear_with_lora = fake_replace_linear_with_lora

        prompts_mod = types.ModuleType("prompts")
        prompts_mod.get_base_prompt = fake_get_base_prompt

        rl_mod = types.ModuleType("reinforcement_learning")
        rl_mod.TrainerGRPO = FakeTrainer

        utils_mod = types.ModuleType("utils")
        utils_mod.get_device = lambda: torch.device("cpu")

        # `scripts.grpo_train` imports `grpo_util` as a top-level module.
        monkeypatch.setitem(sys.modules, "grpo_util", real_grpo_util)
        monkeypatch.setitem(sys.modules, "wandb_grpo", wandb_mod)
        monkeypatch.setitem(sys.modules, "scripts.wandb_grpo", wandb_mod)
        monkeypatch.setitem(sys.modules, "data_preprocessing", data_mod)
        monkeypatch.setitem(sys.modules, "generate", generate_mod)
        monkeypatch.setitem(sys.modules, "parameter_efficient_fine_tuning", peft_mod)
        monkeypatch.setitem(sys.modules, "prompts", prompts_mod)
        monkeypatch.setitem(sys.modules, "reinforcement_learning", rl_mod)
        monkeypatch.setitem(sys.modules, "utils", utils_mod)

        manual_seed_calls = []
        cuda_seed_calls = []
        monkeypatch.setattr(torch, "manual_seed", lambda s: manual_seed_calls.append(s))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "manual_seed_all", lambda s: cuda_seed_calls.append(s)
        )
        monkeypatch.setattr(sys, "argv", ["prog"])

        runpy.run_module("scripts.grpo_train", run_name="__main__")
        calls["manual_seed_calls"] = manual_seed_calls
        calls["cuda_seed_calls"] = cuda_seed_calls
        return calls

    return _run


def test_main_runs_full_training_pipeline(run_grpo_train):
    calls = run_grpo_train()
    assert calls["parse_args_calls"] == 1
    assert calls["trainer_train_calls"] == 1
    assert calls["trainer_train_kwargs"]["steps"] == 2
    assert calls["read_parquet_args"]["file_name"] == "train.parquet"
    assert calls["manual_seed_calls"] == [42]
    assert calls["cuda_seed_calls"] == [42]


def test_main_passes_expected_trainer_arguments(run_grpo_train):
    calls = run_grpo_train(
        steps=9,
        num_rollouts=4,
        inner_epochs=3,
        max_token_length=128,
        top_k=40,
        top_p=0.95,
        kl_coefficient=0.02,
        skip_zero_advantage=True,
    )
    kwargs = calls["trainer_train_kwargs"]
    assert kwargs["steps"] == 9
    assert kwargs["num_rollouts"] == 4
    assert kwargs["inner_epochs"] == 3
    assert kwargs["max_token_length"] == 128
    assert kwargs["top_k"] == 40
    assert kwargs["top_p"] == 0.95
    assert kwargs["kl_coefficient"] == 0.02
    assert kwargs["skip_zero_advantage"] is True


def test_main_wandb_disabled_uses_no_callbacks(run_grpo_train):
    calls = run_grpo_train(wandb=False)
    kwargs = calls["trainer_train_kwargs"]
    assert kwargs["step_callback"] is None
    assert kwargs["checkpoint_callback"] is None
    assert calls["wandb_log_calls"] == []
    assert calls["wandb_checkpoint_calls"] == []


def test_main_lora_path_applies_adapter_replacement(run_grpo_train):
    calls = run_grpo_train(lora=True, lora_rank=8, lora_alpha=32)
    assert calls["replace_lora_calls"] == 1
    assert calls["replace_lora_kwargs"] == {"rank": 8, "alpha": 32}


def test_main_watch_model_flag_controls_wandb_watch(run_grpo_train):
    calls_disabled = run_grpo_train(wandb=True, watch_model=False)
    assert "wandb_watch" not in calls_disabled

    calls_enabled = run_grpo_train(wandb=True, watch_model=True, freq_logs=7)
    assert calls_enabled["wandb_watch"]["log_freq"] == 7
