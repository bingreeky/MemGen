"""PopQA multi-turn web-search environment for MemGen.

Matches `TriviaQAEnv`'s Search-R1 `<search>...</search>` and `<answer>...</answer>`
interaction protocol and retrieval endpoint (`http://127.0.0.1:8001/retrieve`),
scoring final answers by normalized exact match against `possible_answers`.
"""
import os
import re
import string
from typing import Dict, List, Optional, Tuple

from data.base_env import DynamicEnv
from data.utils.retrieval_utils import Retriever

POPQA_SYSTEM_PROMPT = """Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. \
"""


def normalize_answer(text: str) -> str:
    """Standard QA normalization: lowercase, strip articles & punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


class PopQAEnv(DynamicEnv):

    def __init__(self, configs: Optional[Dict] = None):
        super().__init__(configs or {})
        if self.config.get("explorer") is not None:
            self.explorer = self.config["explorer"]
        else:
            self.explorer = Retriever()
            search_url = os.environ.get("POPQA_SEARCH_URL") or self.config.get("search_url")
            if search_url:
                self.explorer.config["search_url"] = search_url
        self.task_config: Dict = {}
        self.done: bool = False
        self.reward: float = 0.0

    def set_env(self, task_config: Dict) -> Tuple[str, str]:
        answers = task_config.get("answer")
        if answers is None:
            answers = task_config.get("possible_answers")
        if answers is None:
            raise ValueError("Please provide 'answer' or 'possible_answers' for the PopQA task.")
        if task_config.get("prompt") is None:
            raise ValueError("Please provide 'prompt' for the PopQA task.")

        self.task_config = dict(task_config)
        self.task_config["answer"] = list(answers) if isinstance(answers, (list, tuple)) else [str(answers)]
        self._reset()
        return POPQA_SYSTEM_PROMPT, task_config["prompt"]

    def _reset(self) -> None:
        self.done = False
        self.reward = 0.0

    def step(self, action: str) -> Tuple[str, float, bool]:
        action = self.preprocess_action(action)
        action_type, action_content = self._process_action(action)

        if action_type == "search":
            try:
                observation = self.explorer.batch_search([action_content])[0]
            except Exception:
                observation = "Cannot find corresponding pages."
            self.done = False
            self.reward = 0.0
        elif action_type == "answer":
            observation = ""
            self.done = True
            self.reward = 1.0 if self._check_answer(action_content, self.task_config["answer"]) else 0.0
        else:
            observation = (
                "\nMy previous action is invalid. "
                "If I want to search, I should put the query between <search> and </search>. "
                "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
                "Let me try again.\n"
            )
            self.done = False
            self.reward = 0.0

        return observation, self.reward, self.done

    @classmethod
    def preprocess_action(cls, action: str) -> str:
        if "</search>" in action:
            return action.split("</search>", 1)[0] + "</search>"
        if "</answer>" in action:
            return action.split("</answer>", 1)[0] + "</answer>"
        return action

    @classmethod
    def _process_action(cls, action: str) -> Tuple[str, str]:
        action = action.strip()

        if "<search>" in action and "</search>" in action:
            start = action.index("<search>") + len("<search>")
            end = action.index("</search>")
            content = action[start:end].strip().split("\n", 1)[0].strip()
            return "search", content

        if "<answer>" in action and "</answer>" in action:
            start = action.index("<answer>") + len("<answer>")
            end = action.index("</answer>")
            content = action[start:end].strip().split("\n", 1)[0].strip()
            return "answer", content

        return "think", action

    @classmethod
    def _check_answer(cls, answer: str, ground_truth: List[str]) -> bool:
        norm_pred = normalize_answer(answer)
        if not norm_pred:
            return False
        for gt in ground_truth:
            if norm_pred == normalize_answer(str(gt)):
                return True
        return False

    def feedback(self) -> float:
        return self.reward

    @classmethod
    def compute_reward(cls, completions: List[str], envs: List["PopQAEnv"], **kwargs) -> List[float]:
        scores: List[float] = []
        for completion, env in zip(completions, envs):
            solution = env.task_config["answer"]
            matches = re.findall(r"<answer>(.*?)</answer>", completion, re.DOTALL)
            if not matches:
                scores.append(0.0)
                continue
            extracted = matches[-1].strip()
            scores.append(1.0 if cls._check_answer(extracted, solution) else 0.0)
        return scores
