import os
import random
from datasets import DatasetDict, load_dataset

from data.base_builder import BaseBuilder
from data.gpqa.env import GPQAEnv


class GPQABuilder(BaseBuilder):

    def get_env_cls(self):
        return GPQAEnv

    def _build_datasets(self) -> DatasetDict:
        gpqa_dir = os.environ.get("MEMGEN_GPQA_DIR")
        if gpqa_dir and os.path.exists(os.path.join(gpqa_dir, "gpqa_diamond.csv")):
            raw_test_dataset = load_dataset("csv", data_files=os.path.join(gpqa_dir, "gpqa_diamond.csv"))["train"]
            diamond_questions = set(q.strip() for q in raw_test_dataset["Question"])
            raw_train_dataset = load_dataset("csv", data_files=os.path.join(gpqa_dir, "gpqa_extended.csv"))["train"].filter(
                lambda ex: ex["Question"].strip() not in diamond_questions
            )
        else:
            raw_test_dataset = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
            diamond_questions = set(q.strip() for q in raw_test_dataset["Question"])
            raw_train_dataset = load_dataset("Idavidrein/gpqa", "gpqa_extended")["train"].filter(
                lambda ex: ex["Question"].strip() not in diamond_questions
            )

        val_size = max(1, int(len(raw_train_dataset) * self.config.get("valid_ratio")))
        split = raw_train_dataset.train_test_split(test_size=val_size, shuffle=True, seed=42)
        raw_train_dataset, raw_valid_dataset = split["train"], split["test"]

        random.seed(42)
        train_dataset = raw_train_dataset.map(self._preprocess).select_columns(self._keep_keys())
        valid_dataset = raw_valid_dataset.map(self._preprocess).select_columns(self._keep_keys())
        test_dataset = raw_test_dataset.map(self._preprocess).select_columns(self._keep_keys())

        dataset_dict = DatasetDict()
        dataset_dict["train"] = train_dataset
        dataset_dict["valid"] = valid_dataset
        dataset_dict["test"] = test_dataset
        return dataset_dict

    def _build_sft_datasets(self) -> DatasetDict:
        return self._build_datasets()

    def _build_rl_datasets(self) -> DatasetDict:
        return self._build_datasets()

    @classmethod
    def _preprocess(cls, example: dict):
        def build_answer_map(candidates: list[str]) -> list[dict]:
            indices = list(range(len(candidates)))
            random.shuffle(indices)
            orders = [chr(ord("A") + i) for i in range(len(candidates))]
            return [
                {"order": orders[idx], "text": candidates[candidate_idx], "is_correct": (candidate_idx == 0)}
                for idx, candidate_idx in enumerate(indices)
            ]

        def build_question(question: str, items: list[dict]) -> str:
            result = question.strip() + "\n\nPlease choose one of the following options:\n"
            for meta in items:
                result += f"{meta['order']}. {meta['text']}\n"
            return result

        def build_answer(rationale: str, items: list[dict]) -> str:
            correct_answer = next((meta["order"] for meta in items if meta.get("is_correct") is True), None)
            assert correct_answer is not None
            return rationale + f"\n\nTherefore, the final answer is \\boxed{{{correct_answer}}}"

        question = example["Question"].strip()
        explanation = example["Explanation"].strip()
        candidates = [
            example["Correct Answer"].strip(),
            example["Incorrect Answer 1"].strip(),
            example["Incorrect Answer 2"].strip(),
            example["Incorrect Answer 3"].strip(),
        ]
        items = build_answer_map(candidates)
        question_str = build_question(question, items)
        answer_str = build_answer(explanation, items)

        format_template = r"""Solve the problem with proper reasoning, and make sure to put the FINAL CHOICE inside \boxed{}."""
        prompt_template = "Question: {prompt}\n"
        processed_prompt = format_template + prompt_template.format(prompt=question_str)

        return {
            "prompt": [{"role": "user", "content": processed_prompt}],
            "completion": [{"role": "assistant", "content": answer_str}],
            "solution": answer_str,
        }

    @classmethod
    def _keep_keys(cls):
        return ["prompt", "completion", "solution"]
