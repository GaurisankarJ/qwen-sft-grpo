import argparse
from pathlib import Path
from typing import Tuple

import torch

from qwen3 import Qwen_3_Model, get_qwen3_config


def _int_or_none(value):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = str(value).strip().lower()
    if value in {"none", "null"}:
        return None
    return int(value)


def parse_args(HYPERPARAMETERS: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO Training Script")

    parser.add_argument(
        "--steps",
        type=int,
        default=HYPERPARAMETERS["steps"],
        help="Number of GRPO training steps",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=HYPERPARAMETERS["learning_rate"],
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=HYPERPARAMETERS["weight_decay"],
        help="Weight decay",
    )
    parser.add_argument(
        "--max_token_length",
        type=int,
        default=HYPERPARAMETERS["max_token_length"],
        help="Maximum generated token length for GRPO rollouts",
    )
    parser.add_argument(
        "--num_rollouts",
        type=int,
        default=HYPERPARAMETERS["num_rollouts"],
        help="Number of GRPO rollouts per sample",
    )
    parser.add_argument(
        "--inner_epochs",
        type=int,
        default=HYPERPARAMETERS["inner_epochs"],
        help="Number of optimization epochs per GRPO step",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=HYPERPARAMETERS["temperature"],
        help="Sampling temperature used for rollouts",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=HYPERPARAMETERS["top_k"],
        help="Top-k sampling value for rollouts",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=HYPERPARAMETERS["top_p"],
        help="Top-p (nucleus) sampling value for rollouts",
    )
    parser.add_argument(
        "--freq_checkpoint",
        type=_int_or_none,
        default=HYPERPARAMETERS["freq_checkpoint"],
        help="Epoch checkpoint frequency",
    )
    parser.add_argument(
        "--freq_logs",
        type=int,
        default=HYPERPARAMETERS["freq_logs"],
        help="Logging frequency in GRPO trainer",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=HYPERPARAMETERS["grad_clip"],
        help="Gradient clipping norm (use <= 0 to disable)",
    )
    parser.add_argument(
        "--progress_update_freq",
        type=int,
        default=HYPERPARAMETERS["progress_update_freq"],
        help="Progress update frequency",
    )
    parser.add_argument(
        "--print_metrics",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["print_metrics"],
        help="Print metrics during GRPO training",
    )
    parser.add_argument(
        "--clip_epsilon",
        type=float,
        default=HYPERPARAMETERS["clip_epsilon"],
        help="PPO clipping epsilon",
    )
    parser.add_argument(
        "--kl_coefficient",
        type=float,
        default=HYPERPARAMETERS["kl_coefficient"],
        help="KL penalty coefficient",
    )
    parser.add_argument(
        "--skip_zero_advantage",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["skip_zero_advantage"],
        help="Skip optimization for samples with zero advantage",
    )
    parser.add_argument(
        "--lora",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["lora"],
        help="LoRA",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=HYPERPARAMETERS["lora_alpha"],
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=HYPERPARAMETERS["lora_rank"],
        help="LoRA rank",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["wandb"],
        help="Enable Weights & Biases logging",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=HYPERPARAMETERS["wandb_project"],
        help="Weights & Biases project name",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=HYPERPARAMETERS["wandb_run_name"],
        help="Optional Weights & Biases run name",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=HYPERPARAMETERS["wandb_entity"],
        help="Optional Weights & Biases entity/user/team",
    )
    parser.add_argument(
        "--wandb_tags",
        type=str,
        nargs="*",
        default=HYPERPARAMETERS["wandb_tags"],
        help="Optional Weights & Biases tags",
    )
    parser.add_argument(
        "--wandb_artifacts",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["wandb_artifacts"],
        help="Enable Weights & Biases artifact uploads",
    )
    parser.add_argument(
        "--watch_model",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["watch_model"],
        help="Enable Weights & Biases model watch hooks",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=HYPERPARAMETERS["seed"],
        help="Random seed used for dataset shuffle",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=HYPERPARAMETERS["model_name"],
        help="Model name",
    )
    parser.add_argument(
        "--model_size",
        type=str,
        default=HYPERPARAMETERS["model_size"],
        help="Model size",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=HYPERPARAMETERS["model_type"],
        help="Model type",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=HYPERPARAMETERS["tokenizer_name"],
        help="Tokenizer file path",
    )
    parser.add_argument(
        "--checkpoint_name",
        type=str,
        default=HYPERPARAMETERS["checkpoint_name"],
        help="Optional checkpoint name to load before train/test",
    )
    parser.add_argument(
        "--apply_chat_template",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["apply_chat_template"],
        help="Apply chat template",
    )
    parser.add_argument(
        "--add_generation_prompt",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["add_generation_prompt"],
        help="Add generation prompt",
    )
    parser.add_argument(
        "--add_thinking",
        action=argparse.BooleanOptionalAction,
        default=HYPERPARAMETERS["add_thinking"],
        help="Add thinking",
    )
    parser.add_argument(
        "--dataset_file_name",
        type=str,
        default=HYPERPARAMETERS["dataset_file_name"],
        help="Dataset file name",
    )

    return parser.parse_args()


def load_model_training(
    model_size: str,
    checkpoint_name: str,
    device: torch.device,
) -> Tuple[Qwen_3_Model, dict]:
    # Get model configuration
    model_config = get_qwen3_config(model_size)

    # Create Qwen 3 model
    model = Qwen_3_Model(**model_config)
    model.to(device)

    if checkpoint_name:
        checkpoint_path = Path("./checkpoints").joinpath(f"{checkpoint_name}.pth")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

        print(f"Loading checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            model.load_state_dict(state_dict["model_state_dict"])
        else:
            model.load_state_dict(state_dict)

    return model, model_config
