"""Versioned prompts live in prompts/*.yaml so changes are reviewed, diffed and traced."""
from functools import lru_cache
from pathlib import Path

import yaml

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"


@lru_cache
def get_prompt(name: str, version: str = "v1") -> dict:
    data = yaml.safe_load((PROMPTS_DIR / f"{name}.{version}.yaml").read_text())
    data["id"] = f"{name}.{version}"
    return data


def system(name: str, version: str = "v1") -> str:
    return get_prompt(name, version)["system"].strip()
