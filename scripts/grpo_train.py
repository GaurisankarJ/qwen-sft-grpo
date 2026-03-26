# python -m scripts.grpo_train

from pathlib import Path

import torch

from data_preprocessing import format_input_musique, read_parquet
from generate import Generator_Qwen_3
from parameter_efficient_fine_tuning import replace_linear_with_lora
from prompts import get_base_prompt
from reinforcement_learning import TrainerGRPO
from utils import get_device

from .grpo_util import load_model_training, parse_args
from .wandb_grpo import WandbLoggerGRPO, build_wandb_grpo_config, count_params

HYPERPARAMETERS = {
    "steps": 5,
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
    "wandb": True,
    "wandb_project": "grpo",
    "wandb_run_name": "grpo_train_001",
    "wandb_entity": "gaurisankarj1996-leiden-university",
    # "wandb_project": "grpo",
    # "wandb_run_name": "grpo",
    # "wandb_entity": "omega",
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


if __name__ == "__main__":
    args = parse_args(HYPERPARAMETERS)

    # Arguments
    steps = args.steps
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay
    max_token_length = args.max_token_length
    num_rollouts = args.num_rollouts
    inner_epochs = args.inner_epochs
    temperature = args.temperature
    top_k = args.top_k
    top_p = args.top_p
    freq_checkpoint = args.freq_checkpoint
    freq_logs = args.freq_logs
    grad_clip = args.grad_clip
    progress_update_freq = args.progress_update_freq
    print_metrics = args.print_metrics
    clip_epsilon = args.clip_epsilon
    kl_coefficient = args.kl_coefficient
    skip_zero_advantage = args.skip_zero_advantage
    lora = args.lora
    lora_alpha = args.lora_alpha
    lora_rank = args.lora_rank
    wandb = args.wandb
    wandb_project = args.wandb_project
    wandb_run_name = args.wandb_run_name
    wandb_entity = args.wandb_entity
    wandb_tags = args.wandb_tags
    wandb_artifacts = args.wandb_artifacts
    watch_model = args.watch_model
    seed = args.seed
    model_name = args.model_name
    model_size = args.model_size
    model_type = args.model_type
    tokenizer_name = args.tokenizer_name
    checkpoint_name = args.checkpoint_name
    apply_chat_template = args.apply_chat_template
    add_generation_prompt = args.add_generation_prompt
    add_thinking = args.add_thinking
    dataset_file_name = args.dataset_file_name

    wandb_logger = WandbLoggerGRPO(
        enabled=wandb,
        project=wandb_project,
        run_name=wandb_run_name,
        entity=wandb_entity,
        tags=wandb_tags,
        config=build_wandb_grpo_config(args),
    )

    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = get_device()
        print(f"Device: {device}")
        wandb_logger.set_summary("device", str(device))

        model, model_config = load_model_training(model_size, checkpoint_name, device)
        total_params, trainable_params = count_params(model=model)
        wandb_logger.set_summary("model_total_params", int(total_params))
        wandb_logger.set_summary("model_trainable_params", int(trainable_params))
        if watch_model:
            wandb_logger.watch_model(model=model, log_freq=max(freq_logs, 1))

        if lora:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total trainable parameters before: {total_params:,}")

            for param in model.parameters():
                param.requires_grad = False

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total trainable parameters after: {total_params:,}")
            replace_linear_with_lora(model, rank=lora_rank, alpha=lora_alpha)

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total trainable LoRA parameters: {total_params:,}")
            wandb_logger.set_summary("lora_trainable_params", int(total_params))

            model.to(device)
        # model = torch.compile(model)

        generator = Generator_Qwen_3(
            model=model,
            num_layers=model_config["num_layers"],
            tokenizer_file_path=Path("qwen3") / "tokenizer" / tokenizer_name,
            model_type=model_type,
            apply_chat_template=apply_chat_template,
            add_generation_prompt=add_generation_prompt,
            add_thinking=add_thinking,
        )

        dataset_path = Path("data") / "musique" / dataset_file_name
        musique_train = read_parquet(
            path=dataset_path.parent, file_name=dataset_path.name
        )
        musique_train_formatted = format_input_musique(musique_train)

        for i, entry in enumerate(musique_train_formatted):
            musique_train_formatted[i]["prompt"] = get_base_prompt(entry["prompt"])

        wandb_logger.set_summary("train_samples", len(musique_train_formatted))
        if wandb_artifacts:
            wandb_logger.log_dataset_artifact(
                dataset_file_path=str(dataset_path),
                model_name=model_name,
                seed=seed,
            )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            learning_rate,
            weight_decay=weight_decay,
        )
        wandb_logger.set_summary("optimizer", "AdamW")

        trainer = TrainerGRPO(
            model=model,
            optimizer=optimizer,
            generator=generator,
            device=device,
        )

        def _wandb_step_callback(metrics: dict) -> None:
            wandb_logger.log(metrics)

        def _wandb_checkpoint_callback(
            checkpoint_path: str, checkpoint_metrics: dict
        ) -> None:
            if wandb_artifacts:
                wandb_logger.log_checkpoint(
                    model_name=model_name,
                    checkpoint_path=checkpoint_path,
                    checkpoint_metrics=checkpoint_metrics,
                )
            else:
                wandb_logger.log(checkpoint_metrics)

        trainer.train(
            data=musique_train_formatted,
            steps=steps,
            num_rollouts=num_rollouts,
            inner_epochs=inner_epochs,
            max_token_length=max_token_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            clip_epsilon=clip_epsilon,
            freq_checkpoint=freq_checkpoint,
            freq_logs=freq_logs,
            grad_clip=grad_clip,
            model_name=model_name,
            progress_update_freq=progress_update_freq,
            print_metrics=print_metrics,
            kl_coefficient=kl_coefficient,
            skip_zero_advantage=skip_zero_advantage,
            step_callback=_wandb_step_callback if wandb else None,
            checkpoint_callback=_wandb_checkpoint_callback if wandb else None,
        )

        step_metrics_history = getattr(trainer, "step_metrics_history", [])
        checkpoint_paths = getattr(trainer, "checkpoint_paths", [])

        wandb_logger.set_summary("num_train_steps", len(step_metrics_history))
        wandb_logger.set_summary("num_checkpoints_written", len(checkpoint_paths))
        if step_metrics_history:
            last_metrics = step_metrics_history[-1]
            wandb_logger.set_summary(
                "final_train_total_loss", float(last_metrics["train/total_loss"])
            )
            wandb_logger.set_summary(
                "final_train_average_reward",
                float(last_metrics["train/average_reward"]),
            )
            wandb_logger.set_summary(
                "final_train_average_advantage",
                float(last_metrics["train/average_advantage"]),
            )
    finally:
        wandb_logger.finish()
