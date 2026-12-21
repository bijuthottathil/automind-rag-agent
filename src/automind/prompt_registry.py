"""Versioned prompts live in prompts/*.yaml so changes are reviewed, diffed and traced.

The code pins one version of each prompt (graph.py, generation/prompts.py, agents/memory.py).
For testing, a request can swap in other versions (`using_versions`): every system() call in
that request, on any thread that copies its context, gets the swapped version. Nothing else
changes, and evals never set it, so release scores always measure the pinned versions.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import yaml

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
EVAL_ONLY = {"judge"}          # graded answers, never answered with; not swappable in the app

_override: ContextVar[dict[str, str] | None] = ContextVar("automind_prompt_override", default=None)


@lru_cache
def get_prompt(name: str, version: str = "v1") -> dict:
    data = yaml.safe_load((PROMPTS_DIR / f"{name}.{version}.yaml").read_text())
    data["id"] = f"{name}.{version}"
    return data


def resolve(name: str, version: str = "v1") -> str:
    """The version this request uses: a test override if one is set, else the pinned one."""
    return (_override.get() or {}).get(name, version)


def system(name: str, version: str = "v1") -> str:
    return get_prompt(name, resolve(name, version))["system"].strip()


def available() -> dict[str, list[str]]:
    """Every prompt and its versions on disk, oldest first: {"router": ["v1", "v2", "v3"], ...}."""
    out: dict[str, list[str]] = {}
    for p in PROMPTS_DIR.glob("*.v*.yaml"):
        name, version = p.name.split(".")[:2]
        if name not in EVAL_ONLY:
            out.setdefault(name, []).append(version)
    return {k: sorted(v, key=lambda x: int(x[1:])) for k, v in sorted(out.items())}


def validate(versions: dict[str, str]) -> dict[str, str]:
    """Only real prompts and versions; raises ValueError naming the first bad one."""
    have = available()
    for name, version in versions.items():
        if version not in have.get(name, []):
            raise ValueError(f"unknown prompt version {name}.{version}")
    return dict(versions)


def active() -> dict[str, str]:
    return dict(_override.get() or {})


@contextmanager
def using_versions(versions: dict[str, str] | None) -> Iterator[dict[str, str]]:
    """Answer with these prompt versions for the duration of the block (testing only)."""
    token = _override.set(validate(versions or {}))
    try:
        yield active()
    finally:
        _override.reset(token)
