from typing import Optional, Tuple, TypedDict

import torch
import torch.nn as nn

from generate import Generator_Qwen_3

from .reward import compute_score


class GRPOLossSample(TypedDict):
    response_text: str
    reward: float
    comment: str
    log_prob: float
    gen_length: int
    input_idx: list[list[int]]
    output_idx: list[list[int]]


class GRPOLossStats(TypedDict):
    total_loss_tensor: torch.Tensor
    total_loss: float
    policy_gradient_loss: float
    clipped_policy_gradient_loss: float
    kl_loss: float
    rollout_rewards: list[float]
    rollout_entropies: list[float]
    advantages: list[float]
    samples: list[GRPOLossSample]


class GRPO:
    def __init__(
        self,
        generator: Generator_Qwen_3,
        device: torch.device,
    ) -> None:
        self.generator = generator
        self.device = device

    def sample_response(
        self,
        model: nn.Module,
        prompt: str,
        max_token_length: int = 512,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        was_training = model.training
        model.eval()

        try:
            input_idx = (
                self.generator.text_to_token_ids(prompt).unsqueeze(0).to(self.device)
            )

            output_idx = self.generator.generate(
                model=model,
                idx=input_idx,
                max_token_length=max_token_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                cache_enabled=True,
            )

            # Get the assistant response text
            # assistant_response_text = self.generator.token_ids_to_text(
            #     output_idx[:, input_idx.shape[-1] :].squeeze(0)
            # )

            response_text = self.generator.token_ids_to_text(output_idx.squeeze(0))

            return input_idx, output_idx, response_text
        finally:
            if was_training:
                model.train()

    def calculate_sequence_logits(
        self,
        model: nn.Module,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        if idx.ndim == 2:
            if idx.shape[0] != 1:
                raise ValueError(f"Batch size must be 1, got {idx.shape}")
            idx = idx.squeeze(0)
        elif idx.ndim != 1:
            raise ValueError(f"Idx must have shape (T,) or (1,T), got {idx.shape}")

        return model(idx.unsqueeze(0)).squeeze(0).float()

    def calculate_sequence_sum_log_probs(
        self,
        prompt_len: int,
        idx: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if idx.ndim == 2:
            if idx.shape[0] != 1:
                raise ValueError(f"Batch size must be 1, got {idx.shape}")
            idx = idx.squeeze(0)
        elif idx.ndim != 1:
            raise ValueError(f"Idx must have shape (T,) or (1,T), got {idx.shape}.")
        if not (1 <= prompt_len <= idx.shape[0]):
            raise ValueError(
                f"Prompt length must be in [1, {idx.shape[0]}], got {prompt_len}"
            )
        if logits.ndim != 2:
            raise ValueError(
                f"Logits must have shape (T, V), got {tuple(logits.shape)}"
            )
        if logits.shape[0] != idx.shape[0]:
            raise ValueError(
                f"Logits length must match idx length, got {logits.shape[0]} vs {idx.shape[0]}"
            )

        # No generated tokens: return a neutral log-prob contribution.
        if idx.shape[0] <= prompt_len:
            return logits.new_tensor(0.0)

        log_probs = torch.log_softmax(logits, dim=-1)
        selected = log_probs[:-1].gather(1, idx[1:].unsqueeze(-1)).squeeze(-1)
        sequence_log_probs = torch.sum(selected[prompt_len - 1 :])

        return sequence_log_probs

    def calculate_sequence_average_entropy(
        self,
        prompt_len: int,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        answer_logits = logits[:-1][prompt_len - 1 :]

        if answer_logits.numel() == 0:
            return logits.new_tensor(0.0)

        probs = torch.softmax(answer_logits, dim=-1)
        log_probs = torch.log_softmax(answer_logits, dim=-1)
        entropy = -torch.sum(probs * log_probs, dim=-1)

        return entropy.mean()

    def calculate_advantage(
        self,
        rewards: torch.Tensor,
        eps: float = 1e-4,
    ) -> torch.Tensor:
        rewards = rewards.to(self.device)

        advantage = rewards - rewards.mean()
        # Bessel's correction is not used here to estimate the population standard deviation
        advantage = advantage / (rewards.std(unbiased=False) + eps)

        return advantage

    def calculate_loss_stats(
        self,
        model: nn.Module,
        old_model: Optional[nn.Module],
        ref_model: Optional[nn.Module],
        prompt: str,
        gold_response: str,
        num_rollouts: int = 5,
        max_token_length: int = 512,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        clip_epsilon: float = 10,
        skip_zero_advantage: bool = False,
        kl_coefficient: Optional[float] = None,
    ) -> GRPOLossStats:
        if num_rollouts < 2:
            raise ValueError("Number of rollouts must be greater than or equal to 2.")
        if clip_epsilon <= 0:
            raise ValueError("Clip epsilon must be greater than 0.")
        if kl_coefficient is not None and kl_coefficient > 0 and ref_model is None:
            raise ValueError(
                "Reference model must be provided when KL coefficient is not None and is greater than 0."
            )

        use_kl = (
            kl_coefficient is not None and kl_coefficient > 0 and ref_model is not None
        )

        rollout_old_log_probs: list[torch.Tensor] = []
        rollout_ref_log_probs: list[torch.Tensor] = []
        rollout_rewards: list[float] = []
        rollout_entropies: list[float] = []
        rollout_input_idx: list[torch.Tensor] = []
        rollout_output_idx: list[torch.Tensor] = []

        samples: list[GRPOLossSample] = []

        if old_model is None:
            old_model = model

        for _ in range(num_rollouts):
            # Step 1: Sample a response
            input_idx, output_idx, response_text = self.sample_response(
                model=old_model,
                prompt=prompt,
                max_token_length=max_token_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            rollout_input_idx.append(input_idx)
            rollout_output_idx.append(output_idx)

            # Step 2: Calculate the reward for the response
            reward, comment = compute_score(
                tokenizer=self.generator.tokenizer,
                solution_str=response_text,
                ground_truth=gold_response,
            )
            rollout_rewards.append(float(reward))

            with torch.no_grad():
                logits = self.calculate_sequence_logits(
                    model=old_model,
                    idx=output_idx,
                )

            # Step 3: Calculate the log probability of the response
            sum_log_prob = self.calculate_sequence_sum_log_probs(
                prompt_len=input_idx.shape[-1],
                idx=output_idx,
                logits=logits,
            )
            rollout_old_log_probs.append(sum_log_prob)

            # Optional Step 3.5: Calculate the log probability of the response using the reference model
            if use_kl:
                with torch.no_grad():
                    ref_logits = self.calculate_sequence_logits(
                        model=ref_model,
                        idx=output_idx,
                    )
                    ref_log_prob = self.calculate_sequence_sum_log_probs(  # noqa: F821
                        prompt_len=input_idx.shape[-1],
                        idx=output_idx,
                        logits=ref_logits,
                    )
                    rollout_ref_log_probs.append(ref_log_prob)

            # Optional Step 3.5: Calculate the entropy of the response
            entropy = self.calculate_sequence_average_entropy(
                prompt_len=input_idx.shape[-1],
                logits=logits,
            )
            rollout_entropies.append(entropy.detach().cpu().item())

            samples.append(
                GRPOLossSample(
                    response_text=response_text,
                    reward=float(reward),
                    comment=comment,
                    log_prob=sum_log_prob.detach().cpu().item(),
                    gen_length=output_idx.shape[-1] - input_idx.shape[-1],
                    input_idx=input_idx.detach().cpu().tolist(),
                    output_idx=output_idx.detach().cpu().tolist(),
                )
            )

        rewards = torch.tensor(rollout_rewards, dtype=torch.float32, device=self.device)

        # Step 4: Calculate the advantage
        advantages = self.calculate_advantage(rewards)

        is_zero_advantage = torch.allclose(
            advantages,
            torch.zeros_like(advantages),
            atol=1e-8,
            rtol=0.0,
        )

        if skip_zero_advantage and is_zero_advantage:
            return GRPOLossStats(
                total_loss_tensor=torch.tensor(0.0, device=self.device),
                total_loss=0.0,
                policy_gradient_loss=0.0,
                clipped_policy_gradient_loss=0.0,
                kl_loss=0.0,
                rollout_rewards=rollout_rewards,
                rollout_entropies=rollout_entropies,
                advantages=advantages.detach().cpu().tolist(),
                samples=samples,
            )

        # Optional Step 4.5: Calculate the KL divergence between the old and reference model
        if use_kl:
            ref_log_probs = torch.stack(rollout_ref_log_probs).to(self.device).detach()

        old_log_probs = torch.stack(rollout_old_log_probs).to(self.device).detach()
        new_log_probs = []

        for input_idx, output_idx in zip(rollout_input_idx, rollout_output_idx):
            logits = self.calculate_sequence_logits(
                model=model,
                idx=output_idx,
            )
            sum_log_prob = self.calculate_sequence_sum_log_probs(
                prompt_len=input_idx.shape[-1],
                idx=output_idx,
                logits=logits,
            )
            new_log_probs.append(sum_log_prob)

        new_log_probs = torch.stack(new_log_probs).to(self.device)

        log_ratio = new_log_probs - old_log_probs

        # Step 5: Calculate ratio
        ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))

        # Step 5.5: Calculate the clipped ratio
        clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)

        # Step 6: PPO style clipping
        unclipped = advantages.detach() * ratio
        clipped = advantages.detach() * clipped_ratio

        objective = torch.where(
            advantages.detach() >= 0,
            torch.minimum(unclipped, clipped),
            torch.maximum(unclipped, clipped),
        )

        # Optional Step 6.5: Calculate the policy gradient loss
        policy_gradient_loss = -(advantages.detach() * new_log_probs).mean()

        # Step 7: Calculate clipped policy gradient loss
        clipped_policy_gradient_loss = -objective.mean()

        # Step 8: Calculate the total loss
        if use_kl:
            kl_loss = kl_coefficient * torch.mean(new_log_probs - ref_log_probs)

            # DeepSeek 3.2 implementation:
            # kl_loss = kl_coefficient * torch.mean(
            #     torch.exp(new_log_probs - old_log_probs)
            #     * (new_log_probs - ref_log_probs)
            # )
        else:
            kl_loss = torch.tensor(0.0, device=self.device)

        total_loss = clipped_policy_gradient_loss + kl_loss

        return GRPOLossStats(
            total_loss_tensor=total_loss,
            total_loss=total_loss.item(),
            policy_gradient_loss=policy_gradient_loss.item(),
            clipped_policy_gradient_loss=clipped_policy_gradient_loss.item(),
            kl_loss=kl_loss.item(),
            rollout_rewards=rollout_rewards,
            rollout_entropies=rollout_entropies,
            advantages=advantages.detach().cpu().tolist(),
            samples=samples,
        )
