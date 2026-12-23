"""ALFWorld text env (TextWorld backend) for MemGen's multi-turn interaction manager."""
import importlib.util
import os
import re
from typing import Dict, List, Optional, Tuple

import yaml

from data.base_env import DynamicEnv

SYSTEM_PROMPT = """You are an agent in a household environment (ALFWorld). Solve the task by issuing exactly ONE command per turn.
Allowed commands (a, b are objects/receptacles, keep their numbers):
go to a | open a | close a | take a from b | put a in/on b | clean a with b | heat a with b | cool a with b | use a | examine a | look | inventory | think: <your reasoning>
Write only the command in your reply, e.g. `go to cabinet 1`."""

_ENV_CACHE: Dict = {}

# ALFWORLD_FEWSHOT=N: append N ReAct demos of the same task type (the standard ReAct/AgentBoard demos,
# reused from GMemory's tasks/prompts/alfworld_prompt.py under ALFWORLD_ROOT). 0 = zero-shot.
_TYPES = {
    "pick_two_obj": "puttwo",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_and_place": "put",
}


def _few_shots(gamefile: str, configs: Optional[Dict] = None) -> str:
    configs = configs or {}
    n_env = os.environ.get("ALFWORLD_FEWSHOT")
    n = int(n_env) if n_env is not None else int(configs.get("fewshot", 0))
    if n <= 0:
        return ""
    if "shots" not in _ENV_CACHE:
        root = os.environ.get("ALFWORLD_ROOT") or configs.get("alfworld_root", ".")
        path = (
            os.environ.get("ALFWORLD_FEWSHOT_PATH")
            or configs.get("fewshot_path")
            or os.path.join(root, "tasks/prompts/alfworld_prompt.py")
        )
        spec = importlib.util.spec_from_file_location("alfworld_prompt", path)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Could not load ALFWorld few-shot prompts from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ENV_CACHE["shots"] = module.alfworld_few_shots
    task_type = next((v for k, v in _TYPES.items() if k in gamefile), None)
    if task_type is None:
        return ""
    demos = [
        _ENV_CACHE["shots"][f"react_{task_type}_{i}"].strip()
        for i in range(n)
        if f"react_{task_type}_{i}" in _ENV_CACHE["shots"]
    ]
    if not demos:
        return ""
    return (
        "\n\nHere are examples of solved tasks (lines starting with '>' are the agent's commands; "
        "in your reply write only the command, without '>'):\n\n" + "\n\n".join(demos)
    )


def _main_env(configs: Optional[Dict] = None):
    configs = configs or {}
    if configs.get("main_env") is not None:
        return configs["main_env"]
    cfg_path = os.environ.get("ALFWORLD_CONFIG") or configs.get("alfworld_config")
    if not cfg_path:
        raise ValueError("Set ALFWORLD_CONFIG env var or dataset.alfworld_config path.")
    cache_key = ("env", cfg_path)
    if cache_key not in _ENV_CACHE:
        import alfworld.agents.environment as alf_env_mod

        with open(cfg_path, "r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        _ENV_CACHE[cache_key] = getattr(alf_env_mod, cfg["env"]["type"])(
            cfg, train_eval=cfg["split"]
        )
    return _ENV_CACHE[cache_key]


class AlfWorldEnv(DynamicEnv):

    def __init__(self, configs: Optional[Dict] = None):
        super().__init__(configs or {})
        max_steps_env = os.environ.get("ALFWORLD_MAX_STEPS")
        self.max_steps = int(max_steps_env) if max_steps_env is not None else int(self.config.get("max_steps", 30))
        self.env = None
        self.done = False
        self.won = False
        self.steps = 0

    def set_env(self, task_config: Dict) -> Tuple[str, str]:
        root = os.environ.get("ALFWORLD_ROOT") or self.config.get("alfworld_root", ".")
        gamefile = task_config["gamefile"]
        full_gamefile = gamefile if os.path.isabs(gamefile) else os.path.join(root, gamefile)

        if self.config.get("env_factory") is not None:
            self.env = self.config["env_factory"](full_gamefile, task_config)
        else:
            main = _main_env(self.config)
            main.game_files = [full_gamefile]
            self.env = main.init_env(batch_size=1)

        obs, _info = self.env.reset()
        self.done, self.won, self.steps = False, False, 0
        text = obs[0] if isinstance(obs, (list, tuple)) else str(obs)
        text = text[text.find("You are in") :] if "You are in" in text else text
        return SYSTEM_PROMPT + _few_shots(gamefile, self.config), text

    @classmethod
    def preprocess_action(cls, action: str) -> str:
        action = action.strip().split("\n")[0].strip().strip("`").strip()
        action = re.sub(r"^(>|Action:|action:)\s*", "", action).strip()
        return action.strip("`").strip()

    def step(self, action: str) -> Tuple[str, float, bool]:
        action = self.preprocess_action(action)
        self.steps += 1
        if action.lower().startswith("think:"):
            obs = "OK."
        else:
            o, _, _d, info = self.env.step([action])
            obs = o[0] if isinstance(o, (list, tuple)) else str(o)
            won_val = info.get("won", [False]) if isinstance(info, dict) else [False]
            self.won = bool(won_val[0] if isinstance(won_val, (list, tuple)) else won_val)
            self.done = self.won
        if self.steps >= self.max_steps:
            self.done = True
        return obs, float(self.won), self.done

    def feedback(self) -> float:
        return float(self.won)

    def close(self) -> None:
        if self.env is not None and hasattr(self.env, "close"):
            try:
                self.env.close()
            except Exception:
                pass
        self.env = None

    @classmethod
    def compute_reward(cls, completions: List[str], envs: List["AlfWorldEnv"], **kwargs) -> List[float]:
        return [float(e.won) for e in envs]
