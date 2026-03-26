import copy
import datetime
import time
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from data_preprocessing import MusiqueEntry
from generate import Generator_Qwen_3
from utils import save_checkpoint, save_csv_logs

from .grpo import GRPO, GRPOLossStats


class TrainerGRPO:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        generator: Generator_Qwen_3,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device if device is not None else next(model.parameters()).device
        self.generator = generator
        self.grpo = GRPO(
            generator=self.generator,
            device=self.device,
        )

        self.timestamp: Optional[datetime.datetime] = None

        self.total_steps = 0
        self.current_step = 0
        self.step_metrics_history: List[Dict[str, float | int]] = []
        self.checkpoint_paths: List[str] = []

    def reset_training_state(self) -> None:
        self.current_step = 0
        self.total_steps = 0
        self.step_metrics_history.clear()
        self.checkpoint_paths.clear()

    def verify_training_parameters(
        self,
        data: List[MusiqueEntry],
        num_rollouts: int,
        inner_epochs: int,
        progress_update_freq: int,
        freq_logs: int,
    ) -> None:
        if len(data) == 0:
            raise ValueError("Training data must not be empty.")
        if inner_epochs < 1:
            raise ValueError("Inner epochs must be at least 1.")
        if num_rollouts < 2:
            raise ValueError("Number of rollouts must be at least 2.")
        if progress_update_freq < 1:
            raise ValueError("Progress update frequency must be at least 1.")
        if freq_logs < 1:
            raise ValueError("Frequency of logs must be at least 1.")

    def save_checkpoint(
        self,
        model_name: str,
        step_idx: int,
        meta_data: Optional[dict] = None,
        suffix: Optional[str] = None,
    ) -> str:
        checkpoint_path = save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            model_name=model_name,
            step_idx=step_idx,
            meta_data=meta_data if meta_data is not None else {},
            suffix=suffix,
        )

        self.checkpoint_paths.append(checkpoint_path)

        return checkpoint_path

    def create_metrics_dict(
        self,
        stats: GRPOLossStats,
    ) -> Dict[str, float | int]:
        average_reward = torch.tensor(stats["rollout_rewards"]).mean().item()
        average_advantage = torch.tensor(stats["advantages"]).mean().item()
        standard_deviation_advantage = (
            torch.tensor(stats["advantages"]).std(unbiased=False).item()
        )
        average_entropy = torch.tensor(stats["rollout_entropies"]).mean().item()
        total_generated_tokens = sum(
            sample["gen_length"] for sample in stats["samples"]
        )
        average_generated_tokens = total_generated_tokens / len(stats["samples"])
        policy_gradient_loss = stats["policy_gradient_loss"]
        clipped_policy_gradient_loss = stats["clipped_policy_gradient_loss"]
        kl_loss = stats["kl_loss"]
        total_loss = stats["total_loss"]

        data = {
            "step": int(self.current_step),
            "total_steps": int(self.total_steps),
            # Average reward should increase over time as model learns
            # An average reward of 1.00 means that all sampled responses are correct, which is desirable
            # But it also means that the training signal has disappeared
            "average_reward": average_reward,
            # Average advantage should be close to 0
            "average_advantage": average_advantage,
            # Standard deviation of advantage should be close to 1
            # When all advantages are identical, which is indicated by a standard deviation that is zero
            # Then the policy gradient becomes zero and no model weight update occur
            "standard_deviation_advantage": standard_deviation_advantage,
            # Low entropy means the model is confident in its predictions (0-0.5)
            # High entropy means the model is not confident in its predictions (>>2)
            "average_entropy": average_entropy,
            "total_generated_tokens": int(total_generated_tokens),
            # Average generated tokens should increase over time as model learns
            "average_generated_tokens": float(average_generated_tokens),
            # Total loss should remain relatively stable (less informative)
            "total_loss": float(total_loss),
            # REINFORCE style
            "policy_gradient_loss": float(policy_gradient_loss),
            # PPO style
            "clipped_policy_gradient_loss": float(clipped_policy_gradient_loss),
            # KL regularization
            "kl_loss": float(kl_loss),
        }

        return data

    def save_csv_logs_metrics(
        self,
        model_name: str,
        data: Dict[str, float | int],
    ) -> None:
        full_path = save_csv_logs(
            data=data,
            name=f"{model_name}_grpo_metrics_{self.timestamp.strftime('%Y%m%d_%H%M%S')}",
        )

        print(f"Metrics for GRPO saved to: {full_path}.")

    def train(
        self,
        data: List[MusiqueEntry],
        steps: int,
        num_rollouts: int,
        inner_epochs: int,
        max_token_length: int,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        grad_clip: Optional[float] = None,
        clip_epsilon: float = 10,
        kl_coefficient: Optional[float] = None,
        skip_zero_advantage: bool = False,
        freq_checkpoint: Optional[int] = None,
        freq_logs: int = 1,
        model_name: str = "qwen_3_0.6b_grpo",
        progress_update_freq: int = 5,
        print_metrics: bool = False,
        step_callback: Optional[Callable[[Dict[str, float | int]], None]] = None,
        checkpoint_callback: Optional[Callable[[str, Dict[str, float | int]], None]] = None,
    ) -> None:
        self.reset_training_state()
        self.verify_training_parameters(
            data=data,
            num_rollouts=num_rollouts,
            inner_epochs=inner_epochs,
            progress_update_freq=progress_update_freq,
            freq_logs=freq_logs,
        )

        self.timestamp = datetime.datetime.now()
        if clip_epsilon <= 0:
            raise ValueError("Clip epsilon must be greater than 0.")

        if not isinstance(steps, int) or steps <= 0:
            steps = len(data)
        self.total_steps = steps
        self.current_step = 0

        self.model.train()

        # Optional: Create a reference model for KL regularization
        if kl_coefficient is not None and kl_coefficient > 0:
            ref_model = copy.deepcopy(self.model).to(self.device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False
        else:
            ref_model = None

        start_time = time.time()
        postfix_every = progress_update_freq if progress_update_freq is not None else 1
        try:
            with tqdm(
                range(steps),
                total=steps,
                desc="GRPO train",
                unit="step",
            ) as pbar:
                for step in pbar:
                    step_start = time.perf_counter()

                    self.current_step = step + 1
                    example = data[step % len(data)]

                    # Step 1: Create a copy of the model for the old model
                    old_model = copy.deepcopy(self.model).to(self.device)
                    old_model.eval()
                    for p in old_model.parameters():
                        p.requires_grad = False
                    stats = None

                    for _ in range(inner_epochs):
                        # Step 2: Calculate the loss statistics
                        stats = self.grpo.calculate_loss_stats(
                            model=self.model,
                            old_model=old_model,
                            ref_model=ref_model,
                            prompt=example["prompt"],
                            gold_response=example["response"],
                            num_rollouts=num_rollouts,
                            max_token_length=max_token_length,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            skip_zero_advantage=skip_zero_advantage,
                            clip_epsilon=clip_epsilon,
                            kl_coefficient=kl_coefficient,
                        )
                        loss = stats["total_loss_tensor"]

                        if loss is None:
                            metrics_data = self.create_metrics_dict(stats=stats)

                            continue

                        metrics_data = self.create_metrics_dict(stats=stats)

                        # Step 2.5: Zero the gradients
                        self.optimizer.zero_grad(set_to_none=True)

                        # Step 3: Backpropagate the loss
                        loss.backward()

                        # Optional Step 4: Clip the gradients (default: no clipping or 1.0)
                        if grad_clip is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), max_norm=grad_clip
                            )

                        # Step 5: Update the model parameters
                        self.optimizer.step()

                    step_time = time.perf_counter() - step_start

                    # Optional Step 6: Save the logs
                    if freq_logs is not None and self.current_step % freq_logs == 0:
                        self.save_csv_logs_metrics(
                            model_name=model_name,
                            data=metrics_data,
                        )

                    current_lr = float(self.optimizer.param_groups[0]["lr"])
                    step_metrics = {
                        "train/global_step": int(self.current_step),
                        "train/total_steps": int(self.total_steps),
                        "train/lr": current_lr,
                        "train/step_time_seconds": float(step_time),
                        "train/average_reward": float(metrics_data["average_reward"]),
                        "train/average_advantage": float(
                            metrics_data["average_advantage"]
                        ),
                        "train/standard_deviation_advantage": float(
                            metrics_data["standard_deviation_advantage"]
                        ),
                        "train/average_entropy": float(metrics_data["average_entropy"]),
                        "train/total_generated_tokens": int(
                            metrics_data["total_generated_tokens"]
                        ),
                        "train/average_generated_tokens": float(
                            metrics_data["average_generated_tokens"]
                        ),
                        "train/total_loss": float(metrics_data["total_loss"]),
                        "train/policy_gradient_loss": float(
                            metrics_data["policy_gradient_loss"]
                        ),
                        "train/clipped_policy_gradient_loss": float(
                            metrics_data["clipped_policy_gradient_loss"]
                        ),
                        "train/kl_loss": float(metrics_data["kl_loss"]),
                    }
                    self.step_metrics_history.append(step_metrics)
                    if step_callback is not None:
                        step_callback(step_metrics)

                    # Optional Step 7: Save the checkpoint
                    if (
                        freq_checkpoint is not None
                        and self.current_step % freq_checkpoint == 0
                    ):
                        checkpoint_path = self.save_checkpoint(
                            model_name=model_name,
                            step_idx=self.current_step,
                        )
                        if checkpoint_callback is not None:
                            checkpoint_callback(
                                checkpoint_path,
                                {
                                    "checkpoint/step": int(self.current_step),
                                    "checkpoint/total_steps": int(self.total_steps),
                                },
                            )

                    if (
                        self.current_step % postfix_every == 0
                        or self.current_step == 1
                        or self.current_step == steps
                    ):
                        pbar.set_postfix({"step_time": f"{step_time:.2f}s"})

                        if print_metrics:
                            tqdm.write(str(metrics_data))

            end_time = time.time()
            execution_time = end_time - start_time
            execution_time_minutes = execution_time / 60

            final_checkpoint_path = self.save_checkpoint(
                model_name=model_name,
                step_idx=self.current_step,
                suffix="final",
            )
            if checkpoint_callback is not None:
                checkpoint_callback(
                    final_checkpoint_path,
                    {
                        "checkpoint/step": int(self.current_step),
                        "checkpoint/total_steps": int(self.total_steps),
                    },
                )
            print(f"Training completed in {execution_time_minutes:.2f} minutes.")

        except KeyboardInterrupt:
            interrupt_checkpoint_path = self.save_checkpoint(
                model_name=model_name,
                step_idx=self.current_step,
                suffix="interrupt",
            )
            if checkpoint_callback is not None:
                checkpoint_callback(
                    interrupt_checkpoint_path,
                    {
                        "checkpoint/step": int(self.current_step),
                        "checkpoint/total_steps": int(self.total_steps),
                    },
                )
            print(
                f"\nKeyboardInterrupt. Saved checkpoint to {interrupt_checkpoint_path}."
            )
