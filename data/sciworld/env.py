"""ScienceWorld text env for MemGen's multi-turn interaction manager.

Follows GMemory's SciworldEnv task protocol, subgoal progress rate, and prompts,
using a single lazily-initialized reusable ScienceWorldEnv JVM per env instance
with safe close() cleanup.
"""
import importlib.util
import os
import re
from typing import Dict, List, Optional, Tuple

from data.base_env import DynamicEnv

SYSTEM_PROMPT = """Now you are an agent in a virtual science school environment, responsible for interacting with various elements.

### **Instructions:**
1. **Thinking Process:**
   - Use the format `think: xxx` whenever you need to reason before acting.

2. **Action Validation:**
   - Always ensure that your action strictly matches the task's requirements.
     - Example: Use `focus on` instead of `look at` if explicitly required by the task.

3. **Available Commands for Guidance:**
   - `check valid actions`: View the list of available actions in the current state.
   - `inventory`: Check the items currently in your possession.

4. **Feasibility Check Before Acting:**
   - Verify whether your intended action is possible in the current location.
     - Example: If `"look around"` does not reveal `"outside"`, you **cannot** move to `"outside"`.
   - Always ensure that your actions align with what is visible and accessible.

5. **Rules**
   - Issue exactly ONE command per turn (or `think: <your reasoning>`).
   - When you believe you have completed the task but the environment has not terminated, it means you have not correctly and fully completed the task. You need to continue trying to complete it.

## Your response should strictly follow the following commands:
- **Manipulation**:
  - `open {OBJ}` / `close {OBJ}`: Interact with a container.
  - `pick up {OBJ}`: Add an object to your inventory.
  - `put down {OBJ}`: Remove an object from your inventory.
  - `move {OBJ} to {OBJ}`: Transfer an object.
  - `pour {OBJ} into {OBJ}`: Pour a substance.
  - `dunk {OBJ} into {OBJ}`: Immerse a container in a liquid.
  - `mix {OBJ}`: Chemically combine contents.

- **Inspection**:
  - `look around`: Survey your surroundings.
  - `look at {OBJ}`: Examine an object closely.
  - `look in {OBJ}`: Peek inside a container.
  - `read {OBJ}`: Review written content.

- **Device Operations**:
  - `activate {OBJ}` / `deactivate {OBJ}`: Toggle a device.
  - `use {OBJ} [on {OBJ}]`: Utilize a device or item.

- **Movement**:
  - `go to {LOC}`: Relocate.

- **Useful**:
  - `eat {OBJ}`: Consume an edible item.
  - `flush {OBJ}`: Activate a flushing mechanism.
  - `focus on {OBJ}`: Direct attention to a particular object.

Where:
- `{OBJ}`: Object
- `{LOC}`: Location"""

_FEWSHOT_CACHE: Dict[str, List[str]] = {}


def build_simplification_str() -> str:
    simplifications = [
        "selfWateringFlowerPots",
        "openContainers",
        "openDoors",
        "noElectricalAction",
    ]
    return ",".join(simplifications)


def _load_sciworld_fewshots(path: str) -> List[str]:
    if path not in _FEWSHOT_CACHE:
        spec = importlib.util.spec_from_file_location("sciworld_prompt", path)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Could not load SciWorld few-shot prompts from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        raw_shots = list(getattr(module, "sciworld_few_shots", []))
        cleaned = []
        for shot in raw_shots:
            text = str(shot)
            # Clean trailing JSON-like metadata if present in GMemory's sciworld_prompt.py
            if '", "instruction":' in text:
                text = text.split('", "instruction":', 1)[0]
            cleaned.append(text.strip())
        _FEWSHOT_CACHE[path] = cleaned
    return _FEWSHOT_CACHE[path]


def _few_shots(configs: Optional[Dict] = None) -> str:
    configs = configs or {}
    n_env = os.environ.get("SCIWORLD_FEWSHOT")
    n = int(n_env) if n_env is not None else int(configs.get("fewshot", 0))
    if n <= 0:
        return ""

    root = os.environ.get("SCIWORLD_ROOT") or configs.get("sciworld_root", ".")
    path = (
        os.environ.get("SCIWORLD_FEWSHOT_PATH")
        or configs.get("fewshot_path")
        or os.path.join(root, "tasks/prompts/sciworld_prompt.py")
    )
    shots = _load_sciworld_fewshots(path)[:n]
    if not shots:
        return ""
    return (
        "\n\nHere are examples of solved ScienceWorld tasks:\n\n"
        + "\n\n".join(shots)
    )


class SciWorldEnv(DynamicEnv):

    def __init__(self, configs: Optional[Dict] = None):
        super().__init__(configs or {})
        max_steps_env = os.environ.get("SCIWORLD_MAX_STEPS")
        self.max_steps = int(max_steps_env) if max_steps_env is not None else int(self.config.get("max_steps", 30))
        self.server_path = os.environ.get("SCIWORLD_SERVER_PATH") or self.config.get("server_path", None)

        # Lazily initialized single reusable JVM per SciWorldEnv instance
        self.env = None
        self.cur_task: Optional[Dict] = None
        self.selected_obs: List[str] = []
        self.finished_sub_goal: List[float] = []
        self.modified_goal: str = ""
        self.difficulty = None
        self.think_counts: int = 0
        self.steps: int = 0
        self.done: bool = False

    def _ensure_env(self):
        if self.env is not None:
            return self.env
        if self.config.get("env_factory") is not None:
            self.env = self.config["env_factory"](self.server_path, self.max_steps)
        else:
            from scienceworld import ScienceWorldEnv

            self.env = ScienceWorldEnv("", self.server_path, envStepLimit=self.max_steps)
        return self.env

    def set_env(self, task_config: Dict) -> Tuple[str, str]:
        additional = task_config.get("additional_info") or {}
        task_name = task_config.get("task_name") or additional.get("env_name")
        var = task_config.get("var") if task_config.get("var") is not None else additional.get("var")
        simplification_str = task_config.get("simplification_str") or build_simplification_str()
        subgoals = task_config.get("subgoals")
        modified_goal = task_config.get("modified_goal") or task_config.get("goal")
        difficulty = task_config.get("difficulty")

        if (
            task_name is None
            or var is None
            or subgoals is None
            or modified_goal is None
        ):
            raise ValueError(
                "SciWorld task_config must provide task_name, var, subgoals, and modified_goal (or goal)."
            )

        backend = self._ensure_env()
        backend.load(taskName=task_name, variationIdx=int(var), simplificationStr=simplification_str)

        self.cur_task = task_config
        self.selected_obs = list(subgoals)
        self.modified_goal = modified_goal
        self.difficulty = difficulty
        self.finished_sub_goal = [0.0 for _ in range(len(self.selected_obs))]
        self.think_counts = 0
        self.steps = 0
        self.done = False

        init_obs, _ = self.reset()
        task_description = (
            f"- Here is your start point(you should check it carefully before you start to action):\n"
            f"{init_obs}\n"
            f"- {modified_goal}* Hint: You should use `look around` command to get some clues. *"
        )
        return SYSTEM_PROMPT + _few_shots(self.config), task_description

    def reset(self) -> Tuple[str, dict]:
        return self._ensure_env().reset()

    def inventory(self):
        return self._ensure_env().inventory()

    @classmethod
    def preprocess_action(cls, action: str) -> str:
        action = action.strip().split("\n")[0].strip().strip("`").strip()
        action = action.replace("<", "").replace(">", "").replace("OK.", "").replace("OK", "").strip()
        action = re.sub(r"^(ACTION:|Action:|action:)\s*", "", action)
        return action.strip()

    def step(self, action: str) -> Tuple[str, float, bool]:
        self.steps += 1
        cleaned = self.preprocess_action(action)

        if "think" in cleaned.lower():
            self.think_counts += 1
            think_feedback = "OK."
            reward = 0.0
            if self.think_counts >= 2:
                think_feedback += "* Warning: You are thinking too much without any actions!"
                reward = -1.0
            done = self.steps >= self.max_steps
            self.done = done
            return think_feedback, reward, done

        self.think_counts = 0
        if cleaned == "check valid actions":
            valid_actions = ", ".join(self._get_action_space())
            observation = f"Choose an action from these valid actions: {valid_actions}"
            done = self.steps >= self.max_steps
            self.done = done
            return observation, 0.0, done

        observation, _, _, _info = self._ensure_env().step(cleaned)
        self._complete_sub_goals(observation)
        done = self._check_is_done()

        if observation == "No known action matches that input.":
            reward = -1.0
        else:
            reward = 1.0 if done else 0.0

        if self.steps >= self.max_steps:
            done = True
        self.done = done
        return observation, float(reward), bool(done)

    def _get_action_space(self, abstract: bool = True) -> List[str]:
        backend = self._ensure_env()
        valid_actions: List[str] = []
        if abstract:
            for act in backend.getPossibleActions():
                if "reset" not in act:
                    valid_actions.append(act)
        else:
            combos = backend.getValidActionObjectCombinationsWithTemplates()
            forbidden_words = ["teleport", "connect", "dunk", "eat", "flush", "close door"]
            for combo in combos:
                val = combo["action"]
                if not any(fw in val for fw in forbidden_words):
                    valid_actions.append(val)
        if "check valid actions" not in valid_actions:
            valid_actions.append("check valid actions")
        return valid_actions

    def _complete_sub_goals(self, obs: str) -> None:
        for i, pattern in enumerate(self.selected_obs):
            if re.search(pattern, obs):
                self.finished_sub_goal[i] = 1.0

    def _check_is_done(self) -> bool:
        return bool(self.selected_obs) and sum(self.finished_sub_goal) >= len(self.selected_obs)

    def _get_progress_rate(self) -> float:
        if not self.finished_sub_goal:
            return 0.0
        return float(sum(self.finished_sub_goal)) / float(len(self.finished_sub_goal))

    def feedback(self) -> float:
        return self._get_progress_rate()

    def close(self) -> None:
        if self.env is not None:
            try:
                if hasattr(self.env, "close"):
                    self.env.close()
            except Exception:
                pass
            finally:
                self.env = None

    def __del__(self):
        self.close()

    @classmethod
    def compute_reward(cls, completions: List[str], envs: List["SciWorldEnv"], **kwargs) -> List[float]:
        return [float(e.feedback()) for e in envs]
