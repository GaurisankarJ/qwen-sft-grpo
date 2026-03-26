# Qwen3 SFT + GRPO

## 0. Introduction
This repository contains two training entrypoints for Qwen3:

- **GRPO** (`scripts/grpo_train.py`): Reinforcement Learning (RL) using GRPO with verifiable rewards.
- **SFT** (`scripts/fine_tune_instruction.py`): Script-based instruction fine-tuning (train) plus optional test response generation and judge-based evaluation.

## 1. Setup (Conda, Python 3.11)
1. Create the environment:
```bash
conda create -n gen_ai python=3.11 -y
```

2. Activate it:
```bash
conda activate gen_ai
```

3. Install dependencies:
```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## 2. Tests
From the repo root (with `gen_ai` activated):

```bash
python -m pytest -q
python -m pytest -vv -rP
python -m pytest --cov -q
```

Individual test files:
- `python -m pytest tests/attention_layer/test_grouped_query_attention_qwen_3.py -q`
- `python -m pytest tests/data_preprocessing/test_data_preprocessing_utils.py -q`
- `python -m pytest tests/evaluation/test_utils.py -q`
- `python -m pytest tests/feed_forward_layers/test_feed_forward_qwen_3.py -q`
- `python -m pytest tests/fine_tuning/test_instruction_trainer.py -q`
- `python -m pytest tests/fine_tuning/test_scheduler.py -q`
- `python -m pytest tests/generate/test_generate_qwen_3.py -q`
- `python -m pytest tests/kv_cache/test_kv_cache.py -q`
- `python -m pytest tests/models/test_model_configs.py -q`
- `python -m pytest tests/models/test_qwen_3.py -q`
- `python -m pytest tests/normalization/test_rms_norm.py -q`
- `python -m pytest tests/parameter_efficient_fine_tuning/test_low_rank_adaptation.py -q`
- `python -m pytest tests/positional_encoding/test_rope.py -q`
- `python -m pytest tests/reinforcement_learning/test_grpo.py -q`
- `python -m pytest tests/reinforcement_learning/test_grpo_trainer.py -q`
- `python -m pytest tests/reinforcement_learning/test_rl_probability_utils.py -q`
- `python -m pytest tests/reinforcement_learning/test_reward.py -q`
- `python -m pytest tests/scripts/test_fine_tune_instruction_main.py -q`
- `python -m pytest tests/scripts/test_fine_tune_instruction_utils.py -q`
- `python -m pytest tests/scripts/test_grpo_train.py -q`
- `python -m pytest tests/scripts/test_grpo_util.py -q`
- `python -m pytest tests/scripts/test_wandb.py -q`
- `python -m pytest tests/tokenizer/test_tokenizer_qwen_3.py -q`
- `python -m pytest tests/transformer_blocks/test_transformer_qwen_3.py -q`
- `python -m pytest tests/utils/test_runtime_utils.py -q`

## 3. Scripts
### GRPO: `scripts/grpo_train.py`
Entry point:
```bash
python -m scripts.grpo_train [args]
```

Example (all args set to the script's default hyperparameters):
```bash
python -m scripts.grpo_train \
  --steps 5 \
  --learning_rate 1e-5 \
  --weight_decay 0.01 \
  --max_token_length 512 \
  --num_rollouts 2 \
  --inner_epochs 2 \
  --temperature 0.9 \
  --top_k 50 \
  --top_p 0.9 \
  --freq_checkpoint none \
  --freq_logs 1 \
  --grad_clip 1.0 \
  --progress_update_freq 1 \
  --print_metrics \
  --clip_epsilon 10 \
  --kl_coefficient 0.001 \
  --no-skip_zero_advantage \
  --no-lora \
  --lora_alpha 16 \
  --lora_rank 16 \
  --wandb \
  --wandb_project grpo \
  --wandb_run_name grpo_train_001 \
  --wandb_entity gaurisankarj1996-leiden-university \
  --wandb_tags grpo \
  --no-wandb_artifacts \
  --no-watch_model \
  --seed 42 \
  --model_name qwen_3_0.6b \
  --model_size 0.6B \
  --model_type base \
  --tokenizer_name qwen_3_base_tokenizer.json \
  --checkpoint_name qwen3_0.6b_base \
  --no-apply_chat_template \
  --no-add_generation_prompt \
  --no-add_thinking \
  --dataset_file_name train.parquet
```

Hyperparameters (from `HYPERPARAMETERS` in the script):
```python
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
```

Expected paths (by default):
- Dataset: `data/musique/<dataset_file_name>` (default: `data/musique/train.parquet`)
- Tokenizer: `qwen3/tokenizer/<tokenizer_name>`
- Checkpoint: `checkpoints/<checkpoint_name>.pth`

### SFT: `scripts/fine_tune_instruction.py`
Entry point:
```bash
python -m scripts.fine_tune_instruction --train|--test|--eval [args]
```

Example (all args set to the script's default hyperparameters, train mode):
```bash
python -m scripts.fine_tune_instruction \
  --train \
  --test_data_path instruction_tuning_data_with_response_qwen3_0.6b_base_20260309_152002.json \
  --model_name qwen3_0.6b_base \
  --model_size 0.6B \
  --model_type instruct \
  --tokenizer_file_path ./tokenizer/qwen_3_instruct_tokenizer.json \
  --checkpoint_path qwen3_0.6b_base \
  --apply_chat_template \
  --add_generation_prompt \
  --no-add_thinking \
  --dataset_file_path instruction_tuning_data.json \
  --no-shuffle_before_split \
  --batch_size 8 \
  --no-shuffle \
  --drop_last \
  --num_workers 0 \
  --ignore_index -100 \
  --mask_inputs \
  --max_length 1024 \
  --learning_rate 1e-4 \
  --weight_decay 0.1 \
  --num_epochs 1 \
  --freq_evaluation 25 \
  --iter_evaluation 50 \
  --show_progress_bar \
  --progress_update_freq 20 \
  --grad_clip 1.0 \
  --seed 42 \
  --evaluation_model llama3.2:3b \
  --initial_learning_rates 5e-8 \
  --learning_rate_warmup_percentage 5 \
  --peak_learning_rates 1e-4 \
  --cosine_decay \
  --minimum_learning_rates_percentage 30 \
  --warmup \
  --lora \
  --lora_rank 16 \
  --lora_alpha 16 \
  --wandb \
  --wandb_project sft \
  --wandb_run_name test \
  --wandb_entity omega \
  --wandb_tags sft lora \
  --no-wandb_artifacts
```
`freq_checkpoint` defaults to `None` in `HYPERPARAMETER_INSTRUCTION_TUNING`; this CLI parser expects an `int` for `--freq_checkpoint`, so keep it omitted to use that default.

Hyperparameters (from `HYPERPARAMETER_INSTRUCTION_TUNING` in the script):
```python
HYPERPARAMETER_INSTRUCTION_TUNING = {
    "model_name": "qwen3_0.6b_base",
    "model_size": "0.6B",
    "model_type": "instruct",
    "tokenizer_file_path": "./tokenizer/qwen_3_instruct_tokenizer.json",
    "dataset_file_path": "instruction_tuning_data.json",
    "checkpoint_path": "qwen3_0.6b_base",
    "batch_size": 8,
    "learning_rate": 1e-4,
    "weight_decay": 0.1,
    "num_epochs": 1,
    "freq_evaluation": 25,
    "iter_evaluation": 50,
    "max_length": 1024,
    "ignore_index": -100,
    "mask_inputs": True,
    "shuffle": False,
    "drop_last": True,
    "num_workers": 0,
    "progress_update_freq": 20,
    "grad_clip": 1.0,
    "show_progress_bar": True,
    "freq_checkpoint": None,
    "apply_chat_template": True,
    "add_generation_prompt": True,
    "add_thinking": False,
    "shuffle_before_split": False,
    "seed": 42,
    "evaluation_model": "llama3.2:3b",
    "test_data_path": "instruction_tuning_data_with_response_qwen3_0.6b_base_20260309_152002.json",
    "warmup": True,
    "cosine_decay": True,
    "initial_learning_rates": [5e-8],
    "peak_learning_rates": [1e-4],
    "learning_rate_warmup_percentage": 5,
    "minimum_learning_rates_percentage": 30,
    "lora": True,
    "lora_rank": 16,
    "lora_alpha": 16,
    "wandb": True,
    "wandb_project": "sft",
    "wandb_run_name": "test",
    "wandb_entity": "omega",
    "wandb_tags": ["sft", "lora"],
    "wandb_artifacts": False,
}
```

Expected paths (by default):
- Dataset JSON: `data/<dataset_file_path>`
- Checkpoint: `checkpoints/<checkpoint_path>.pth`
- Tokenizer: `tokenizer/qwen_3_instruct_tokenizer.json`

Notes:
- `--eval` requires **Ollama** running locally (the code checks an `ollama` process and calls `http://localhost:11434/api/chat`).

## 4. W&B Setup
### Optional setup
```bash
python -m pip install wandb
wandb login
```

Enable W&B logging:
- GRPO:
```bash
python -m scripts.grpo_train --wandb
```
- SFT:
```bash
python -m scripts.fine_tune_instruction --train --wandb
```

### Run W&B Locally (Docker)
```bash
# 1) Start Docker Desktop/daemon first.

# 2) If container already exists, start it:
docker start wandb-local

# 3) If you need a fresh container, recreate it:
docker rm -f wandb-local
docker run --platform linux/amd64 -d -v wandb:/vol -p 8080:8080 --name wandb-local wandb/local

# 4) Verify it is running:
docker ps -a | grep wandb-local
docker logs -f wandb-local

# 5) Point wandb CLI/SDK to local server and login:
export WANDB_BASE_URL=http://localhost:8080
wandb login --host http://localhost:8080

# 6) Run training against local server:
python -m scripts.grpo_train --wandb --wandb_entity omega --wandb_project grpo
python -m scripts.fine_tune_instruction --train --wandb --wandb_entity omega --wandb_project sft
```

## 5. GRPO
### GRPO Example

```bash
python -m scripts.grpo_train \
  --steps 1 \
  --learning_rate 1e-5 \
  --weight_decay 0.01 \
  --max_token_length 512 \
  --num_rollouts 2 \
  --inner_epochs 2 \
  --temperature 0.9 \
  --top_k 50 \
  --top_p 0.9 \
  --freq_checkpoint none \
  --freq_logs 1 \
  --grad_clip 1.0 \
  --progress_update_freq 1 \
  --print_metrics \
  --clip_epsilon 10 \
  --kl_coefficient 0.001 \
  --no-skip_zero_advantage \
  --no-lora \
  --lora_alpha 16 \
  --lora_rank 16 \
  --no-wandb \
  --wandb_project grpo \
  --wandb_run_name grpo \
  --wandb_entity omega \
  --wandb_tags grpo \
  --no-wandb_artifacts \
  --no-watch_model \
  --seed 42 \
  --model_name qwen_3_0.6b \
  --model_size 0.6B \
  --model_type base \
  --tokenizer_name qwen_3_base_tokenizer.json \
  --checkpoint_name qwen3_0.6b_base \
  --no-apply_chat_template \
  --no-add_generation_prompt \
  --no-add_thinking \
  --dataset_file_name train.parquet
```

### CLI Arguments (`scripts.grpo_train`)

Boolean flags use `BooleanOptionalAction`, so you can pass either `--flag` or `--no-flag`.

### Optimization / GRPO core

- `--steps`  
  Meaning: number of GRPO steps to run.  
  Default: `5`  
  Example: `--steps 500`

- `--learning_rate`  
  Meaning: AdamW learning rate.  
  Default: `1e-5`  
  Example: `--learning_rate 5e-6`

- `--weight_decay`  
  Meaning: AdamW weight decay.  
  Default: `0.01`  
  Example: `--weight_decay 0.05`

- `--num_rollouts`  
  Meaning: number of sampled rollouts per prompt per step.  
  Default: `2`  
  Example: `--num_rollouts 4`

- `--inner_epochs`  
  Meaning: number of optimization passes per step.  
  Default: `2`  
  Example: `--inner_epochs 3`

- `--clip_epsilon`  
  Meaning: PPO clipping epsilon.  
  Default: `10`  
  Example: `--clip_epsilon 5`

- `--kl_coefficient`  
  Meaning: KL penalty coefficient (set to `0` to disable KL penalty).  
  Default: `0.001`  
  Example: `--kl_coefficient 0.01`

- `--skip_zero_advantage` / `--no-skip_zero_advantage`  
  Meaning: skip optimization when all advantages are zero.  
  Default: `False`  
  Example: `--skip_zero_advantage`

### Generation / sampling

- `--max_token_length`  
  Meaning: max generated token length per rollout.  
  Default: `512`  
  Example: `--max_token_length 1024`

- `--temperature`  
  Meaning: sampling temperature for rollouts.  
  Default: `0.9`  
  Example: `--temperature 0.7`

- `--top_k`  
  Meaning: top-k sampling cutoff.  
  Default: `50`  
  Example: `--top_k 40`

- `--top_p`  
  Meaning: nucleus sampling cutoff.  
  Default: `0.9`  
  Example: `--top_p 0.95`

### Logging / checkpoints / run behavior

- `--freq_checkpoint`  
  Meaning: save checkpoint every N steps (`none` disables periodic checkpointing).  
  Default: `None`  
  Example: `--freq_checkpoint 50`

- `--freq_logs`  
  Meaning: save CSV metrics every N steps.  
  Default: `1`  
  Example: `--freq_logs 10`

- `--grad_clip`  
  Meaning: gradient clipping max norm (`<= 0` disables clipping).  
  Default: `1.0`  
  Example: `--grad_clip 0.5`

- `--progress_update_freq`  
  Meaning: tqdm/progress update interval in steps.  
  Default: `1`  
  Example: `--progress_update_freq 5`

- `--print_metrics` / `--no-print_metrics`  
  Meaning: print per-step metrics to console.  
  Default: `True`  
  Example: `--no-print_metrics`

- `--seed`  
  Meaning: random seed for reproducibility.  
  Default: `42`  
  Example: `--seed 1234`

### LoRA

- `--lora` / `--no-lora`  
  Meaning: enable LoRA adapters on linear layers.  
  Default: `False`  
  Example: `--lora`

- `--lora_alpha`  
  Meaning: LoRA alpha scaling.  
  Default: `16`  
  Example: `--lora_alpha 32`

- `--lora_rank`  
  Meaning: LoRA rank.  
  Default: `16`  
  Example: `--lora_rank 8`

### W&B

- `--wandb` / `--no-wandb`  
  Meaning: enable/disable Weights & Biases logging.  
  Default: `True`  
  Example: `--wandb`

- `--wandb_project`  
  Meaning: W&B project name.  
  Default: `grpo`  
  Example: `--wandb_project grpo-experiments`

- `--wandb_run_name`  
  Meaning: W&B run display name.  
  Default: `grpo_train_001`  
  Example: `--wandb_run_name run_a100_lr1e5`

- `--wandb_entity`  
  Meaning: W&B entity (user or team).  
  Default: `gaurisankarj1996-leiden-university`  
  Example: `--wandb_entity omega`

- `--wandb_tags`  
  Meaning: optional list of W&B tags.  
  Default: `["grpo"]`  
  Example: `--wandb_tags grpo baseline debug`

- `--wandb_artifacts` / `--no-wandb_artifacts`  
  Meaning: upload dataset/checkpoint artifacts to W&B.  
  Default: `False`  
  Example: `--wandb_artifacts`

- `--watch_model` / `--no-watch_model`  
  Meaning: enable/disable `wandb.watch(...)` parameter/gradient hook logging.  
  Default: `False`  
  Example: `--watch_model`

### Model / tokenizer / data inputs

- `--model_name`  
  Meaning: model/run label used in outputs/checkpoints.  
  Default: `qwen_3_0.6b`  
  Example: `--model_name qwen_3_0.6b_grpo_run1`

- `--model_size`  
  Meaning: size key passed to model config loader.  
  Default: `0.6B`  
  Example: `--model_size 0.6B`

- `--model_type`  
  Meaning: model type for generator/tokenizer behavior.  
  Default: `base`  
  Example: `--model_type base`

- `--tokenizer_name`  
  Meaning: tokenizer JSON filename under `qwen3/tokenizer`.  
  Default: `qwen_3_base_tokenizer.json`  
  Example: `--tokenizer_name qwen_3_base_tokenizer.json`

- `--checkpoint_name`  
  Meaning: checkpoint basename loaded from `checkpoints/<checkpoint_name>.pth`.  
  Default: `qwen3_0.6b_base`  
  Example: `--checkpoint_name qwen3_0.6b_instruct`

- `--apply_chat_template` / `--no-apply_chat_template`  
  Meaning: apply chat template in tokenizer/generation pipeline.  
  Default: `False`  
  Example: `--apply_chat_template`

- `--add_generation_prompt` / `--no-add_generation_prompt`  
  Meaning: include generation prompt tokens.  
  Default: `False`  
  Example: `--add_generation_prompt`

- `--add_thinking` / `--no-add_thinking`  
  Meaning: include thinking tags/tokens (if supported).  
  Default: `False`  
  Example: `--add_thinking`

- `--dataset_file_name`  
  Meaning: parquet filename under `data/musique`.  
  Default: `train.parquet`  
  Example: `--dataset_file_name train.parquet`


---

## 6. SFT (Instruction Fine-Tuning)

This project includes a script-based pipeline for instruction fine-tuning and evaluation:
- Script entrypoint: `scripts/fine_tune_instruction.py`
- CLI + helpers: `scripts/fine_tune_instruction_utils.py`

## Run the Script

At least one mode is required:
- `--train` for fine-tuning
- `--test` for evaluation + generating responses on test split

### Train

```bash
python -m scripts.fine_tune_instruction --train
```

### Test

```bash
python -m scripts.fine_tune_instruction --test
```

### Train + Test in one run

```bash
python -m scripts.fine_tune_instruction --train --test
```

### Example with custom options

```bash
python -m scripts.fine_tune_instruction \
  --train \
  --model_name qwen3_0.6b_base_run1 \
  --checkpoint_path qwen3_0.6b_base \
  --dataset_file_path instruction_tuning_data.json \
  --batch_size 2 \
  --max_length 1024 \
  --learning_rate 5e-5 \
  --num_epochs 1 \
  --freq_evaluation 100 \
  --iter_evaluation 50 \
  --show_progress_bar \
  --save_logs
```

### CLI Arguments (`scripts/fine_tune_instruction.py`)

Note: boolean flags use `BooleanOptionalAction`, so you can pass either `--flag` or `--no-flag`.

### Mode flags

- `--train` (default: `False`): enable training path.
- `--test` (default: `False`): enable evaluation + response generation path.
- `--eval` (default: `False`): run model-judge evaluation on response JSON.
- `--test_data_path` (default: from hyperparameters): optional JSON path used by `--eval`.

### Model and tokenizer

- `--model_name` (default: `qwen3_0.6b_base`): run/model label used in output names.
- `--model_size` (default: `0.6B`): model config key for `get_qwen3_config`.
- `--model_type` (default: `instruct`): model type passed into generator.
- `--tokenizer_file_path` (default: `./tokenizer/qwen_3_instruct_tokenizer.json`): tokenizer JSON path.
- `--checkpoint_path` (default: `qwen3_0.6b_base`): checkpoint basename loaded from `./checkpoints/<name>.pth`.

### Prompt formatting

- `--apply_chat_template` / `--no-apply_chat_template` (default: `True`): apply tokenizer chat template.
- `--add_generation_prompt` / `--no-add_generation_prompt` (default: `True`): append generation prompt tokens.
- `--add_thinking` / `--no-add_thinking` (default: `False`): include thinking tags where supported.

### Dataset and split

- `--dataset_file_path` (default: `instruction_tuning_data.json`): input dataset JSON file.
- `--shuffle_before_split` / `--no-shuffle_before_split` (default: `False`): shuffle dataset before 85/10/5 split.
- `--seed` (default: `42`): random seed used for pre-split shuffle.

### Dataloader and sequence settings

- `--batch_size` (default: `8`): batch size for train/val/test dataloaders.
- `--shuffle` / `--no-shuffle` (default: `False`): shuffle training dataloader.
- `--drop_last` / `--no-drop_last` (default: `True`): drop incomplete final batch in training dataloader.
- `--num_workers` (default: `0`): dataloader workers.
- `--ignore_index` (default: `-100`): label ignore index for loss.
- `--mask_inputs` / `--no-mask_inputs` (default: `True`): mask user prompt tokens in labels.
- `--max_length` (default: `1024`): max sequence length (also used as generation max length in test mode).

### Optimization and scheduling

- `--learning_rate` (default: `1e-4`): AdamW learning rate.
- `--weight_decay` (default: `0.1`): AdamW weight decay.
- `--num_epochs` (default: `1`): number of training epochs.
- `--grad_clip` (default: `1.0`): gradient clipping max norm; values `<= 0` disable clipping.

### Logging, evaluation, checkpoints

- `--freq_evaluation` (default: `25`): evaluate every N training steps.
- `--iter_evaluation` (default: `50`): number of batches used during each evaluation call.
- `--evaluation_model` (default: `llama3.2:3b`): model used in `--eval` scoring.
- `--save_logs` / `--no-save_logs` (default: `True`): save CSV logs from trainer.
- `--wandb` / `--no-wandb` (default: `True`): enable/disable Weights & Biases experiment tracking.
- `--wandb_project` (default: `sft`): wandb project name.
- `--wandb_run_name` (default: `test`): optional wandb run display name.
- `--wandb_entity` (default: `omega`): optional wandb entity/user/team.
- `--wandb_tags` (default: `["sft", "lora"]`): optional wandb tags (space-separated list).
- `--wandb_artifacts` / `--no-wandb_artifacts` (default: `False`): enable/disable wandb dataset/checkpoint artifact uploads.
- `--show_progress_bar` / `--no-show_progress_bar` (default: `True`): toggle tqdm progress display.
- `--progress_update_freq` (default: `20`): update tqdm postfix every N steps.
- `--freq_checkpoint` (default: `None`): save checkpoint every N epochs (`None` disables periodic checkpointing).

### Scheduler and LoRA

- `--warmup` / `--no-warmup` (default: `True`): enable/disable warmup schedule.
- `--cosine_decay` / `--no-cosine_decay` (default: `True`): enable/disable cosine decay.
- `--initial_learning_rates` (default: `[5e-8]`): initial LR(s), one per optimizer param group.
- `--peak_learning_rates` (default: `[1e-4]`): peak LR(s), one per optimizer param group.
- `--learning_rate_warmup_percentage` (default: `5`): warmup duration as percentage of total steps.
- `--minimum_learning_rates_percentage` (default: `30`): min LR as percentage of peak LR.
- `--lora` / `--no-lora` (default: `True`): enable/disable LoRA replacement.
- `--lora_alpha` (default: `16`): LoRA alpha.
- `--lora_rank` (default: `16`): LoRA rank.
