import json
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import datasets
import pandas as pd
import requests

DATA_PATH = "data/"


def download_data(url: str, file_name: str):
    os.makedirs(DATA_PATH, exist_ok=True)
    file_path = os.path.join(DATA_PATH, file_name)

    response = requests.get(url, timeout=30)

    response.raise_for_status()
    with open(file_path, "wb") as f:
        f.write(response.content)


def download_data_stream(url: str, file_name: str):
    os.makedirs(DATA_PATH, exist_ok=True)
    file_path = os.path.join(DATA_PATH, file_name)

    if Path(file_path).exists():
        print(f"{file_path} already exists. Skipping download.")
        return

    response = requests.get(url, stream=True, timeout=60)

    response.raise_for_status()
    with open(file_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)


def read_file(file_name: str) -> str:
    full_path = os.path.join(DATA_PATH, file_name)

    with open(full_path, "r", encoding="utf-8") as f:
        text = f.read()

    return text


def read_tsv(file_name: str) -> pd.DataFrame:
    full_path = os.path.join(DATA_PATH, file_name)

    tsv = pd.read_csv(
        full_path,
        sep="\t",
    )

    return tsv


def read_parquet(path: Optional[Path], file_name: str) -> pd.DataFrame:
    if path is None:
        full_path = os.path.join(DATA_PATH, file_name)
    else:
        full_path = os.path.join(path, file_name)

    return pd.read_parquet(full_path)


def read_json(file_name: str) -> List[Dict[str, str]]:
    full_path = os.path.join(DATA_PATH, file_name)

    with open(full_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    return json_data


def save_json(data: List[Dict[str, str]], file_name: str) -> None:
    full_path = os.path.join(DATA_PATH, file_name)
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    print(f"Saved {file_name} to {full_path}")


def unzip_file(zip_name: str):
    full_path_zip = os.path.join(DATA_PATH, zip_name)

    with zipfile.ZipFile(full_path_zip, "r") as zip_ref:
        zip_ref.extractall(DATA_PATH)


def rename_tsv(file_name: str, new_file_name: str):
    full_path = os.path.join(DATA_PATH, file_name)

    os.rename(full_path, Path(DATA_PATH) / f"{new_file_name}.tsv")


def download_and_save_dataset(dataset_name: str, *args: Any) -> datasets.Dataset:
    dataset = datasets.load_dataset(dataset_name, *args)

    project_root = Path(__file__).resolve().parents[1]
    data_root = project_root / DATA_PATH
    data_root.mkdir(parents=True, exist_ok=True)

    dataset.save_to_disk(str(data_root / f"{dataset_name}.json"))
    print(f"Saved {dataset_name} to {data_root / f'{dataset_name}.json'}")

    return dataset


class MusiqueEntry(TypedDict):
    prompt: str
    response: List[str]


def format_input_musique(data: pd.DataFrame) -> List[MusiqueEntry]:
    return [
        {
            "prompt": entry["question"],
            "response": dict(entry["reward_model"])["ground_truth"],
        }
        for _, entry in data.iterrows()
    ]


def format_instruction_tuning_data(entry: Dict[str, str]) -> Dict[str, str]:
    """
    Format a single instruction-tuning sample into the Qwen3 chat prompt format.

    Expected input schema:
      - entry["instruction"]: the user task
      - entry["input"]: optional context ("" if none)
      - entry["output"]: the target assistant response
    """

    input_text = f": {entry['input']}" if entry["input"] else ""
    formatted_input = (
        f"<|im_start|>user\n{entry['instruction']}{input_text}\n<|im_end|>\n"
    )
    formatted_output = f"<|im_start|>assistant\n{entry['output']}\n<|im_end|>"

    return {
        "input": formatted_input,
        "output": formatted_output,
    }
