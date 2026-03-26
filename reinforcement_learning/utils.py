from typing import Optional, Tuple

import torch
import torch.nn as nn

from generate import Generator_Qwen_3


def calculate_next_token_probabilities(
    model: nn.Module,
    idx: torch.Tensor,
    device: torch.device,
    show: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if idx.ndim != 2:
        raise ValueError("idx must be a 2D tensor of shape [batch, seq_len].")
    if idx.shape[1] < 2:
        raise ValueError("idx must contain at least 2 tokens per sequence.")

    idx = idx.to(device)
    model.eval()

    logits = model(idx)
    logits = logits[:, :-1, :]

    probs = torch.softmax(logits, dim=-1)

    next_tok_idx = idx[:, 1:]
    next_tok_probs = probs.gather(
        dim=-1,
        index=next_tok_idx.unsqueeze(-1),
    ).squeeze(-1)

    next_tok_log_probs = torch.log(next_tok_probs.clamp_min(1e-12))
    next_tok_joint_log_probs = next_tok_log_probs.sum(dim=-1)
    next_tok_joint_probs = torch.exp(next_tok_joint_log_probs)

    if show:
        print(f"Next token probabilities: {next_tok_probs}")
        print(f"Next token joint probabilities: {next_tok_joint_probs}")
        print(f"Next token log probabilities: {next_tok_log_probs}")
        print(f"Next token joint log probabilities: {next_tok_joint_log_probs}")

    return (
        next_tok_probs,
        next_tok_joint_probs,
        next_tok_log_probs,
        next_tok_joint_log_probs,
    )


def calculate_average_log_probability(
    model: nn.Module,
    prompt_idx: torch.Tensor,
    idx: torch.Tensor,
    device: torch.device,
    show: bool = False,
) -> float:
    if prompt_idx.ndim == 0:
        raise ValueError("prompt_idx must contain at least one token.")

    prompt_length = prompt_idx.shape[-1]
    if prompt_length < 1:
        raise ValueError("prompt_idx must contain at least one token.")
    if idx.shape[-1] <= prompt_length:
        raise ValueError(
            "idx must contain at least one continuation token beyond prompt_idx."
        )

    _, _, next_tok_log_probs, _ = calculate_next_token_probabilities(
        model=model,
        idx=idx,
        device=device,
        show=show,
    )

    start_idx = prompt_length - 1

    return next_tok_log_probs[:, start_idx:].mean().item()


def sample_response(
    generator: Generator_Qwen_3,
    prompt: str,
    max_token_length: int = 512,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    input_ids = generator.text_to_token_ids(prompt).unsqueeze(0)

    output_ids = generator.generate(
        idx=input_ids,
        max_token_length=max_token_length,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        cache_enabled=True,
    )

    response_ids = output_ids.squeeze(0)[input_ids.shape[-1] :]

    return output_ids, input_ids, generator.token_ids_to_text(response_ids)


def calculate_advantage(
    rewards: torch.Tensor,
    device: torch.device,
    eps: Optional[float] = 1e-4,
) -> torch.Tensor:
    rewards = rewards.clone().to(device)

    advantage = rewards - rewards.mean()
    advantage = advantage / (rewards.std() + eps)

    return advantage


def calculate_sequence_log_probs(
    model: nn.Module,
    idx: torch.Tensor,
    prompt_len: int,
    logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    logits = (
        logits.squeeze(0).float()
        if logits is not None
        else model(idx.unsqueeze(0)).squeeze(0).float()
    )

    log_probs = torch.log_softmax(logits, dim=-1)
    selected = log_probs[:-1].gather(1, idx[1:].unsqueeze(-1)).squeeze(-1)
    sequence_log_probs = torch.sum(selected[prompt_len - 1 :])

    return sequence_log_probs
