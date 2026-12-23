from importlib import import_module

from data.base_builder import BaseBuilder
from data.base_env import (
    BaseEnv,
    StaticEnv,
    DynamicEnv,
)
from data.gpqa.builder import GPQABuilder
from data.gsm8k.builder import GSM8KBuilder
from data.kodcode.builder import KodCodeBuilder
from data.triviaqa.builder import TriviaQABuilder

_DATA_BUILDER_MAP = {
    "gpqa": GPQABuilder,
    "gsm8k": GSM8KBuilder,
    "kodcode": KodCodeBuilder,
    "triviaqa": TriviaQABuilder,
    "popqa": ("data.popqa.builder", "PopQABuilder"),
    "alfworld": ("data.alfworld.builder", "AlfWorldBuilder"),
    "sciworld": ("data.sciworld.builder", "SciWorldBuilder"),
}

def get_data_builder(dataset_cfg) -> BaseBuilder:
    name = dataset_cfg.get("name")
    if name not in _DATA_BUILDER_MAP:
        raise ValueError(f"Unsupported dataset: {name}")

    entry = _DATA_BUILDER_MAP[name]
    if isinstance(entry, tuple):
        module_path, cls_name = entry
        builder_cls = getattr(import_module(module_path), cls_name)
    else:
        builder_cls = entry
    builder = builder_cls(dataset_cfg)

    return builder