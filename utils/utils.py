import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

DATA_PATH = "data/"


# Get MPS if available
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        print("Using MPS device")
        device = torch.device("mps")
    elif torch.cuda.is_available():
        print("Using CUDA device")
        device = torch.device("cuda")
    else:
        print("No GPU device found, falling back to CPU")
        device = torch.device("cpu")

    return device


# Count the number of parameters in the model
def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Calculate the model memory size
def calculate_model_memory_size(
    model: torch.nn.Module,
    input_dtype: torch.dtype = torch.float32,
) -> float:
    total_params = 0
    total_grads = 0
    total_buffers = 0

    for param in model.parameters():
        # Calculate total number of elements per parameter
        param_size = param.numel()
        total_params += param_size
        # Check if gradients are stored for this parameter
        if param.requires_grad:
            total_grads += param_size

    # Calculate buffer size (non-parameters that require memory)
    total_buffers = sum(buf.numel() for buf in model.buffers())

    # Size in bytes = (Number of elements) * (Size of each element in bytes)
    # We assume parameters and gradients are stored in the same type as input dtype
    element_size = torch.tensor(0, dtype=input_dtype).element_size()
    total_memory_bytes = (total_params + total_grads + total_buffers) * element_size

    # Convert bytes to gigabytes
    total_memory_gb = total_memory_bytes / (1024**3)

    return total_memory_gb


# Print the model memory size
def print_model_memory_size(model: torch.nn.Module) -> None:
    model_memory_size_float32 = calculate_model_memory_size(
        model=model,
        input_dtype=torch.float32,
    )
    model_memory_size_bfloat16 = calculate_model_memory_size(
        model=model,
        input_dtype=torch.bfloat16,
    )

    print(f"float32 (PyTorch default): {model_memory_size_float32:.2f} GB")
    print(f"bfloat16: {model_memory_size_bfloat16:.2f} GB")


# Print the generate stats
def print_generate_stats(
    output_token_ids: torch.Tensor,
    start_time: float,
    end_time: float,
) -> None:
    total_time = end_time - start_time

    print(f"\n\nTime: {total_time:.2f} sec")
    print(f"{int(output_token_ids.numel() / total_time)} tokens/sec")

    for name, backend in (
        ("CUDA", getattr(torch, "cuda", None)),
        ("XPU", getattr(torch, "xpu", None)),
    ):
        if backend is not None and backend.is_available():
            device_type = output_token_ids.device.type
            if device_type != name.lower():
                warnings.warn(
                    f"{name} is available but tensors are on "
                    f"{device_type}. Memory stats may be 0."
                )
            if hasattr(backend, "synchronize"):
                backend.synchronize()
            max_mem_bytes = backend.max_memory_allocated()
            max_mem_gb = max_mem_bytes / (1024**3)
            print(f"Max {name} memory allocated: {max_mem_gb:.2f} GB")
            backend.reset_peak_memory_stats()


def append_csv_metrics(
    csv_log_path,
    step_idx,
    total_steps,
    loss,
    reward_avg,
    avg_response_len,
):
    if not csv_log_path.exists():
        csv_log_path.write_text(
            "step,total_steps,loss,reward_avg,avg_response_len\n",
            encoding="utf-8",
        )
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{step_idx},{total_steps},{loss:.6f},{reward_avg:.6f},"
            f"{avg_response_len:.6f}\n"
        )


# Save the logs to a CSV file
def save_csv_logs(
    data: dict,
    name: str,
    full_path: Optional[Path] = None,
) -> Path:
    folder = "logs"
    os.makedirs(folder, exist_ok=True)

    if full_path is None:
        full_path = Path(folder) / f"{name}.csv"

    columns = list(data.keys())

    if not full_path.exists():
        full_path.write_text(
            ",".join(columns) + "\n",
            encoding="utf-8",
        )

    with full_path.open("a", encoding="utf-8") as f:
        f.write(",".join(str(value) for value in data.values()) + "\n")

    return full_path


# Save the checkpoint
def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step_idx: int,
    meta_data: dict,
    model_name: str = "qwen_3_0.6b_grpo",
    suffix: Optional[str] = None,
) -> str:
    folder = "checkpoints"
    os.makedirs(folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_name = f"checkpoint_{model_name}_step_{step_idx}_timestamp_{timestamp}"
    if suffix is not None:
        file_name += f"_{suffix}"
    file_name += ".pth"

    full_path = os.path.join(folder, file_name)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step_idx": step_idx,
            "meta_data": meta_data,
        },
        full_path,
    )

    print(f"Checkpoint for {model_name} saved to: {full_path}.")

    return full_path
