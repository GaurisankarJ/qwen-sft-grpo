from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch


def build_wandb_grpo_config(args) -> dict:
    return {
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_token_length": args.max_token_length,
        "num_rollouts": args.num_rollouts,
        "inner_epochs": args.inner_epochs,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "freq_checkpoint": args.freq_checkpoint,
        "freq_logs": args.freq_logs,
        "grad_clip": args.grad_clip,
        "progress_update_freq": args.progress_update_freq,
        "print_metrics": args.print_metrics,
        "clip_epsilon": args.clip_epsilon,
        "kl_coefficient": args.kl_coefficient,
        "skip_zero_advantage": args.skip_zero_advantage,
        "lora": args.lora,
        "lora_alpha": args.lora_alpha,
        "lora_rank": args.lora_rank,
        "wandb_artifacts": args.wandb_artifacts,
        "watch_model": args.watch_model,
        "seed": args.seed,
        "model_name": args.model_name,
        "model_size": args.model_size,
        "model_type": args.model_type,
        "tokenizer_name": args.tokenizer_name,
        "checkpoint_name": args.checkpoint_name,
        "apply_chat_template": args.apply_chat_template,
        "add_generation_prompt": args.add_generation_prompt,
        "add_thinking": args.add_thinking,
        "dataset_file_name": args.dataset_file_name,
    }


def count_params(model: torch.nn.Module) -> tuple[int, int]:
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    return total_params, trainable_params


class WandbLoggerGRPO:
    def __init__(
        self,
        enabled: bool,
        project: Optional[str],
        run_name: Optional[str],
        entity: Optional[str],
        tags: Optional[list[str]],
        config: dict,
    ) -> None:
        self.enabled = enabled
        self.wandb: Any = None
        self.run: Any = None

        if not self.enabled:
            return

        try:
            import wandb as wandb_module  # type: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(
                "wandb is enabled but not installed. Install with `pip install wandb` "
                "or run with `--no-wandb`."
            ) from exc

        self.wandb = wandb_module
        self.run = self.wandb.init(
            project=project,
            name=run_name,
            entity=entity,
            tags=tags,
            config=config,
        )
        self.define_default_metrics()

    def define_default_metrics(self) -> None:
        if self.run is None:
            return
        self.wandb.define_metric("train/global_step")
        self.wandb.define_metric("train/*", step_metric="train/global_step")
        self.wandb.define_metric("checkpoint/step")
        self.wandb.define_metric("checkpoint/*", step_metric="checkpoint/step")

    def log(self, payload: dict) -> None:
        if self.run is None:
            return
        self.run.log(payload)

    def set_summary(self, key: str, value: Any) -> None:
        if self.run is None:
            return
        self.run.summary[key] = value

    def watch_model(self, model: torch.nn.Module, log_freq: int) -> None:
        if self.run is None or not hasattr(self.wandb, "watch"):
            return
        self.wandb.watch(model, log="all", log_freq=log_freq)

    def log_dataset_artifact(
        self,
        dataset_file_path: str,
        model_name: str,
        seed: int,
    ) -> None:
        if self.run is None or not hasattr(self.wandb, "Artifact"):
            return
        dataset_path = Path(dataset_file_path)
        if not dataset_path.exists():
            return
        dataset_artifact = self.wandb.Artifact(
            name=f"{model_name}-dataset",
            type="dataset",
            metadata={
                "dataset_file_path": str(dataset_path),
                "seed": seed,
            },
        )
        dataset_artifact.add_file(str(dataset_path))
        self.run.log_artifact(dataset_artifact)

    def log_checkpoint(
        self,
        model_name: str,
        checkpoint_path: str,
        checkpoint_metrics: dict,
    ) -> None:
        if self.run is None:
            return
        self.run.log(checkpoint_metrics)
        if not hasattr(self.wandb, "Artifact"):
            return
        checkpoint_step = checkpoint_metrics.get("checkpoint/step", "unknown")
        checkpoint_artifact = self.wandb.Artifact(
            name=f"{model_name}-checkpoint-step{checkpoint_step}",
            type="model",
            metadata=checkpoint_metrics,
        )
        checkpoint_artifact.add_file(checkpoint_path)
        self.run.log_artifact(checkpoint_artifact)

    def finish(self) -> None:
        if self.run is None:
            return
        self.run.finish()
