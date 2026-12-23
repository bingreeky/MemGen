"""ScienceWorld dataset builder for MemGen SFT, GRPO, and multi-turn evaluation.

Supports:
- 90 evaluation/RL tasks from `SCIWORLD_TASKS` env var or `dataset.<mode>.tasks_path`
  (GMemory's `data/sciworld/test.jsonl` format or already-normalized JSON/JSONL).
- SFT datasets via `MEMGEN_SFT_TRAIN` env var or `dataset.sft.train_path`
  (JSON/JSONL/HF disk with `messages` or ShareGPT `conversations`), optional
  `MEMGEN_SFT_VALID` / `valid_path`.
"""
import json
import os
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict, load_from_disk

from data.base_builder import BaseBuilder
from data.sciworld.env import SciWorldEnv, build_simplification_str


def _load_records(path: str) -> List[Dict]:
    if os.path.isdir(path):
        ds = load_from_disk(path)
        return [dict(row) for row in ds]
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in handle if line.strip()]
        data = json.load(handle)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("data", "tasks", "examples", "train"):
                if isinstance(data.get(key), list):
                    return data[key]
        raise ValueError(f"Unsupported JSON structure in {path}")


def _normalize_sft_record(record: Dict) -> Dict:
    if "messages" in record and record["messages"] is not None:
        return {"messages": record["messages"]}
    if "conversations" in record and record["conversations"] is not None:
        role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        messages = []
        for turn in record["conversations"]:
            role = role_map.get(turn.get("from", turn.get("role", "")))
            if role is None:
                raise ValueError(f"Unsupported conversation role: {turn}")
            messages.append({"role": role, "content": turn.get("value", turn.get("content", ""))})
        return {"messages": messages}
    if "prompt" in record and "completion" in record:
        return {"prompt": record["prompt"], "completion": record["completion"]}
    raise ValueError(f"SFT record must contain 'messages', 'conversations', or ('prompt', 'completion'): {list(record.keys())}")


def _normalize_task_record(item: Dict, idx: int) -> Dict:
    additional = item.get("additional_info") or {}
    task_name = item.get("task_name") or additional.get("env_name")
    var = item.get("var") if item.get("var") is not None else additional.get("var")
    modified_goal = item.get("modified_goal") or item.get("goal") or item.get("prompt", "")
    subgoals = list(item.get("subgoals") or [])
    difficulty = item.get("difficulty", "")
    simplification_str = item.get("simplification_str") or build_simplification_str()

    if task_name is None or var is None:
        raise ValueError(f"SciWorld task record {idx} missing task_name/env_name or var: {item}")

    return {
        "id": item.get("id", idx),
        "task_name": task_name,
        "var": int(var),
        "modified_goal": modified_goal,
        "subgoals": subgoals,
        "difficulty": difficulty,
        "simplification_str": simplification_str,
        "prompt": item.get("prompt", modified_goal),
    }


class SciWorldBuilder(BaseBuilder):

    def __init__(self, cfg: Optional[dict] = None):
        self.full_cfg = cfg or {}
        super().__init__(self.full_cfg)
        self.config = self.config or {}

    def get_env_cls(self):
        return SciWorldEnv

    def _resolve_path(self, env_key: str, cfg_key: str) -> Optional[str]:
        return os.environ.get(env_key) or self.config.get(cfg_key) or self.full_cfg.get(cfg_key)

    def _load_task_dataset(self, path: str) -> Dataset:
        rows = [_normalize_task_record(r, idx) for idx, r in enumerate(_load_records(path))]
        return Dataset.from_list(rows)

    def _split_train_valid(self, ds: Dataset, valid_ratio: float, seed: int = 42) -> tuple[Dataset, Dataset]:
        if len(ds) < 2 or valid_ratio <= 0:
            return ds, ds
        valid_size = max(1, min(len(ds) - 1, int(len(ds) * valid_ratio)))
        split = ds.train_test_split(test_size=valid_size, shuffle=True, seed=seed)
        return split["train"], split["test"]

    def _build_sft_datasets(self) -> DatasetDict:
        train_path = self._resolve_path("MEMGEN_SFT_TRAIN", "train_path")
        if not train_path:
            # Eval-only fallback when dataset.mode defaults to sft and only SCIWORLD_TASKS is set.
            return self._build_rl_datasets()

        sft_records = [_normalize_sft_record(r) for r in _load_records(train_path)]
        full_train_ds = Dataset.from_list(sft_records)

        valid_path = self._resolve_path("MEMGEN_SFT_VALID", "valid_path")
        if valid_path:
            train_ds = full_train_ds
            valid_ds = Dataset.from_list([_normalize_sft_record(r) for r in _load_records(valid_path)])
        else:
            valid_ratio = float(self.config.get("valid_ratio", 0.1))
            seed = int(self.config.get("seed", 42))
            train_ds, valid_ds = self._split_train_valid(full_train_ds, valid_ratio, seed=seed)

        tasks_path = self._resolve_path("SCIWORLD_TASKS", "tasks_path")
        test_ds = self._load_task_dataset(tasks_path) if tasks_path else valid_ds

        return DatasetDict({"train": train_ds, "valid": valid_ds, "test": test_ds})

    def _build_rl_datasets(self) -> DatasetDict:
        tasks_path = self._resolve_path("SCIWORLD_TASKS", "tasks_path")
        if not tasks_path:
            raise ValueError("Set SCIWORLD_TASKS env var or dataset.<mode>.tasks_path for ScienceWorld tasks.")
        test_ds = self._load_task_dataset(tasks_path)

        valid_ratio = float(self.config.get("valid_ratio", 0.1))
        seed = int(self.config.get("seed", 42))

        train_tasks_path = self._resolve_path("SCIWORLD_TRAIN_TASKS", "train_tasks_path")
        valid_tasks_path = self._resolve_path("SCIWORLD_VALID_TASKS", "valid_tasks_path")
        if train_tasks_path:
            full_train_ds = self._load_task_dataset(train_tasks_path)
            if valid_tasks_path:
                train_ds = full_train_ds
                valid_ds = self._load_task_dataset(valid_tasks_path)
            else:
                train_ds, valid_ds = self._split_train_valid(full_train_ds, valid_ratio, seed=seed)
        else:
            train_ds = test_ds
            valid_size = min(len(test_ds), max(4, int(len(test_ds) * valid_ratio)))
            valid_ds = test_ds.select(range(valid_size))

        return DatasetDict({"train": train_ds, "valid": valid_ds, "test": test_ds})
