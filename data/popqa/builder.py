"""PopQA dataset builder for MemGen cross-dataset evaluation and multi-turn workflows.

PopQA (`akariasai/PopQA`, `test` split) has no dedicated training split; per the
MemGen paper (Section app:train-dataset), models trained on TriviaQA are evaluated
zero-shot on PopQA. When `mode == "sft"`, this builder supports either a local
`MEMGEN_SFT_TRAIN` dataset or falling back to `TriviaQABuilder` for train/valid
while keeping PopQA as the test split.
"""
import json
import os
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

from data.base_builder import BaseBuilder
from data.popqa.env import PopQAEnv


def parse_possible_answers(raw_answers) -> List[str]:
    """Parse PopQA's JSON-encoded `possible_answers` field into a list of answer strings."""
    if raw_answers is None:
        return []
    if isinstance(raw_answers, list):
        return [str(a).strip() for a in raw_answers if str(a).strip()]
    if isinstance(raw_answers, str):
        stripped = raw_answers.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(a).strip() for a in parsed if str(a).strip()]
            return [str(parsed).strip()]
        except json.JSONDecodeError:
            return [stripped]
    return [str(raw_answers).strip()]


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
            for key in ("data", "examples", "train", "test"):
                if isinstance(data.get(key), list):
                    return data[key]
        raise ValueError(f"Unsupported JSON structure in {path}")


def _normalize_sft_record(record: Dict) -> Dict:
    if "messages" in record and record["messages"] is not None:
        return {"messages": record["messages"]}
    if "conversations" in record and record["conversations"] is not None:
        role_map = {
            "system": "system",
            "human": "user",
            "user": "user",
            "gpt": "assistant",
            "assistant": "assistant",
        }
        messages = []
        for turn in record["conversations"]:
            role = role_map.get(turn.get("from", turn.get("role", "")))
            if role is None:
                raise ValueError(f"Unsupported conversation role: {turn}")
            messages.append({"role": role, "content": turn.get("value", turn.get("content", ""))})
        return {"messages": messages}
    if "prompt" in record and "completion" in record:
        return {"prompt": record["prompt"], "completion": record["completion"]}
    raise ValueError(
        f"SFT record must contain 'messages', 'conversations', or ('prompt', 'completion'): {list(record.keys())}"
    )


class PopQABuilder(BaseBuilder):

    def __init__(self, cfg: Optional[dict] = None):
        self.full_cfg = cfg or {}
        super().__init__(self.full_cfg)
        self.config = self.config or {}

    def get_env_cls(self):
        return PopQAEnv

    def _resolve_path(self, env_key: str, cfg_key: str) -> Optional[str]:
        return os.environ.get(env_key) or self.config.get(cfg_key) or self.full_cfg.get(cfg_key)

    def _load_popqa_test(self) -> Dataset:
        local_path = self._resolve_path("POPQA_DATA_FILE", "data_file")
        if local_path:
            lower = local_path.lower()
            if os.path.isdir(local_path):
                raw_test = load_from_disk(local_path)
                if isinstance(raw_test, DatasetDict):
                    raw_test = raw_test.get("test", next(iter(raw_test.values())))
            elif lower.endswith(".parquet"):
                raw_test = load_dataset("parquet", data_files={"test": local_path})["test"]
            elif lower.endswith(".jsonl") or lower.endswith(".json"):
                raw_test = Dataset.from_list(_load_records(local_path))
            else:
                raw_test = load_dataset("json", data_files={"test": local_path})["test"]
        else:
            raw_test = load_dataset("akariasai/PopQA", split="test")

        test_ds = raw_test.map(self._rl_preprocess).select_columns(self._rl_keep_keys())

        limit_env = os.environ.get("POPQA_TEST_LIMIT") or os.environ.get("MEMGEN_TEST_LIMIT")
        if limit_env:
            limit = int(limit_env)
            if limit < 0:
                raise ValueError(f"Invalid POPQA_TEST_LIMIT={limit_env!r}; expected non-negative integer.")
            test_ds = test_ds.select(range(min(limit, len(test_ds))))

        return test_ds

    def _split_train_valid(self, ds: Dataset, valid_ratio: float, seed: int = 42) -> tuple[Dataset, Dataset]:
        if len(ds) < 2 or valid_ratio <= 0:
            return ds, ds
        valid_size = max(1, min(len(ds) - 1, int(len(ds) * valid_ratio)))
        split = ds.train_test_split(test_size=valid_size, shuffle=True, seed=seed)
        return split["train"], split["test"]

    def _build_sft_datasets(self) -> DatasetDict:
        test_ds = self._load_popqa_test()

        train_path = self._resolve_path("MEMGEN_SFT_TRAIN", "train_path")
        if train_path:
            full_train = Dataset.from_list([_normalize_sft_record(r) for r in _load_records(train_path)])
            valid_path = self._resolve_path("MEMGEN_SFT_VALID", "valid_path")
            if valid_path:
                train_ds = full_train
                valid_ds = Dataset.from_list([_normalize_sft_record(r) for r in _load_records(valid_path)])
            else:
                valid_ratio = float(self.config.get("valid_ratio", 0.1))
                seed = int(self.config.get("seed", 42))
                train_ds, valid_ds = self._split_train_valid(full_train, valid_ratio, seed=seed)
            return DatasetDict({"train": train_ds, "valid": valid_ds, "test": test_ds})

        if self.config.get("fallback_to_triviaqa", True):
            from data.triviaqa.builder import TriviaQABuilder

            triviaqa_cfg = {
                "name": "triviaqa",
                "mode": "sft",
                "sft": {"valid_ratio": float(self.config.get("valid_ratio", 0.1))},
            }
            triviaqa_ds = TriviaQABuilder(triviaqa_cfg).get_dataset_dict()
            return DatasetDict(
                {
                    "train": triviaqa_ds["train"],
                    "valid": triviaqa_ds["valid"],
                    "test": test_ds,
                }
            )

        stub_n = min(8, len(test_ds))
        stub = test_ds.select(range(stub_n))
        return DatasetDict({"train": stub, "valid": stub, "test": test_ds})

    def _build_rl_datasets(self) -> DatasetDict:
        test_ds = self._load_popqa_test()
        stub_n = min(8, len(test_ds))
        stub = test_ds.select(range(stub_n))
        return DatasetDict({"train": stub, "valid": stub, "test": test_ds})

    @classmethod
    def _rl_preprocess(cls, example: Dict) -> Dict:
        question = str(example.get("question") or example.get("prompt", "")).strip()
        raw_answers = example.get("possible_answers")
        if raw_answers is None:
            raw_answers = example.get("answer")
        answers = parse_possible_answers(raw_answers)
        return {
            "prompt": question,
            "answer": answers,
            "possible_answers": answers,
        }

    @classmethod
    def _rl_keep_keys(cls) -> List[str]:
        return ["prompt", "answer", "possible_answers"]
