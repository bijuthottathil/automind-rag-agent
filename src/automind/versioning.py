"""App versions in MLflow: one LoggedModel per configuration, registered when its eval passes.

A version is everything that changes answers: the provider and the model behind each role, the
prompt versions, the retrieval settings, the local embedding and reranker models, and the code
(a hash of the files under src/ and prompts/). Its 8-character fingerprint is the same on the Mac
and in a container, and any change makes a new one.

Names are release numbers you choose. releases.json maps each release to the fingerprint it was
cut from; `make release VERSION=2` records the current one. The running configuration is named
- "automind-Version2" when its fingerprint is a recorded release,
- "automind-Version2-dev-1a2b3c4d" when something changed since the latest release (Version2),
- "automind-dev-1a2b3c4d" before the first release,
so a name always means exactly one configuration.

The code hash reads the files themselves, not git, because images are built without .git. The
git commit is recorded with each version for tracing back (from git, or from GIT_SHA, which the
Dockerfile takes as a build arg) but is left out of the fingerprint: a commit that only touches
docs or tests does not change answers, so it does not make a new version.

- The API activates the version at startup, so every live trace links to it, and stamps it on
  each run (agent_runs.app_version).
- `make eval` links its metrics to the version and, only when every gate passes, registers it
  in the Model Registry as "automind" with the alias "candidate". Promote a candidate by
  pointing the "champion" alias at it in the MLflow UI.
"""
import hashlib
import json
import logging
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from automind.config import get_settings, model_for

REGISTERED_NAME = "automind"
MODEL_EXPERIMENT = "automind"   # LoggedModels live here, whichever experiment logs a run
CANDIDATE = "candidate"
ROOT = Path(__file__).parents[2]
RETRIEVAL_KEYS = ("chunk_strategy", "use_hybrid", "use_metadata_filters",
                  "use_per_model_retrieval", "use_review_summaries", "use_reranker",
                  "use_rewrite", "rerank_top_n", "bm25_k", "vector_k", "rrf_k",
                  "min_top_score", "min_supporting_chunks")
CODE_DIRS = ("src", "prompts")
SKIP_PARTS = {"__pycache__", ".DS_Store"}   # what the image's .dockerignore leaves out too
SKIP_SUFFIXES = {".pyc", ".pyo"}
NOT_FINGERPRINTED = ("git_commit",)         # recorded, but does not name the version
RELEASES_FILE = ROOT / "releases.json"      # {"1": "<fingerprint>", "2": ...}
log = logging.getLogger("automind.versioning")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def code_hash(root: Path = ROOT) -> str:
    """Hash of every file under src/ and prompts/ (path and content), from the files on disk,
    so the same code gives the same hash with or without a git checkout."""
    h = hashlib.sha256()
    for d in CODE_DIRS:
        for p in sorted((root / d).rglob("*")):
            if (not p.is_file() or SKIP_PARTS.intersection(p.parts)
                    or p.suffix in SKIP_SUFFIXES):
                continue
            h.update(p.relative_to(root).as_posix().encode() + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest()[:8]


def git_commit() -> str:
    return os.environ.get("GIT_SHA") or _git("rev-parse", "--short", "HEAD") or "unknown"


def prompt_versions() -> dict[str, str]:
    """The version of every prompt the graph uses (v1 unless graph.py pins another)."""
    from automind.agents import graph

    versions = {p.name.split(".")[0]: "v1" for p in (ROOT / "prompts").glob("*.v1.yaml")}
    from automind.agents.memory import MEMORY_PROMPT
    from automind.generation.prompts import ANSWER_PROMPT

    versions.update(router=graph.ROUTER_PROMPT, sql_filter=graph.SQL_FILTER_PROMPT,
                    inventory_answer=graph.INVENTORY_ANSWER_PROMPT, analyst=graph.ANALYST_PROMPT,
                    answer=ANSWER_PROMPT, memory=MEMORY_PROMPT)
    versions.pop("judge", None)   # eval-only: recorded in the report, not in the app version
    return dict(sorted(versions.items()))


def app_config() -> dict[str, str]:
    """Everything that changes the app's answers, as flat strings (MLflow params)."""
    s = get_settings()
    return {
        "llm_provider": s.llm_provider,
        **{f"model_{role}": model_for(role) for role in ("router", "generation", "judge")},
        **{f"prompt_{name}": v for name, v in prompt_versions().items()},
        **{k: str(getattr(s, k)) for k in RETRIEVAL_KEYS},
        "embedding_model": s.embedding_model,
        "reranker_model": s.reranker_model,
        "code_hash": code_hash(),
        "git_commit": git_commit(),
    }


def fingerprint(cfg: dict[str, str]) -> str:
    kept = {k: v for k, v in cfg.items() if k not in NOT_FINGERPRINTED}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:8]


def _release_key(v: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in v.split("."))


def releases(path: Path | None = None) -> dict[str, str]:
    """Recorded releases, {version: fingerprint}; empty if there is no releases.json."""
    path = path or RELEASES_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def release_name(fp: str, rel: dict[str, str]) -> str:
    """The name for fingerprint `fp` given the recorded releases (see the module docstring)."""
    hits = [v for v, f in rel.items() if f == fp]
    if hits:
        return f"automind-Version{max(hits, key=_release_key)}"
    if rel:
        return f"automind-Version{max(rel, key=_release_key)}-dev-{fp}"
    return f"automind-dev-{fp}"


@lru_cache
def version() -> tuple[str, dict[str, str]]:
    """(name, config) of the running configuration, e.g. ("automind-Version1", {...})."""
    cfg = app_config()
    fp = fingerprint(cfg)
    name = release_name(fp, releases())
    return name, {**cfg, "fingerprint": fp, "release": name.removeprefix("automind-")}


def cut_release(number: str, path: Path | None = None) -> str:
    """Record the current configuration as release `number` in releases.json. Refuses to reuse a
    number for a different configuration. Returns the fingerprint."""
    path = path or RELEASES_FILE
    if not number or not all(p.isdigit() for p in number.split(".")):
        raise ValueError(f"release must be numbers like 2 or 2.1, got {number!r}")
    rel = releases(path)
    fp = fingerprint(app_config())
    if number in rel and rel[number] != fp:
        raise ValueError(f"Version{number} already records {rel[number]}; the current "
                         f"configuration is {fp}. Pick a new number.")
    rel[number] = fp
    path.write_text(json.dumps(dict(sorted(rel.items(), key=lambda kv: _release_key(kv[0]))),
                               indent=2) + "\n")
    return fp


def version_name() -> str | None:
    """The version name for stamping runs; None if it cannot be worked out."""
    try:
        return version()[0]
    except Exception:  # noqa: BLE001 - versioning must never break a request
        return None


def activate() -> str | None:
    """Find or create this configuration's LoggedModel in the current tracking server and make
    it the active model for every thread, so traces link to it. Returns its model id, or None
    if MLflow is unavailable (logged, never raised)."""
    try:
        import mlflow
        from mlflow.entities import LoggedModelStatus

        name, cfg = version()
        exp = mlflow.get_experiment_by_name(MODEL_EXPERIMENT)
        exp_id = exp.experiment_id if exp else mlflow.create_experiment(MODEL_EXPERIMENT)
        found = mlflow.search_logged_models(experiment_ids=[exp_id], max_results=1,
                                            filter_string=f"name = '{name}'",
                                            output_format="list")
        if found:
            model_id = found[0].model_id
        else:
            model_id = mlflow.initialize_logged_model(
                name=name, experiment_id=exp_id, params=cfg, model_type="agent",
                tags={"app": "automind"}).model_id
            mlflow.finalize_logged_model(model_id, LoggedModelStatus.READY)
        mlflow.set_active_model(model_id=model_id)
        # The active model is per thread; new threads (API workers, LangGraph's parallel
        # researchers) take their default from this variable.
        os.environ["MLFLOW_ACTIVE_MODEL_ID"] = model_id
        return model_id
    except Exception as e:  # noqa: BLE001
        log.warning("mlflow model version unavailable: %s", e)
        return None


def register(model_id: str, scores: dict) -> str | None:
    """Register a version that passed every gate as REGISTERED_NAME, tag it with its eval
    scores and point the "candidate" alias at it. A version registered before is re-tagged
    with the new scores instead of registered twice. Returns the registry version number."""
    try:
        import mlflow
        from mlflow import MlflowClient

        client = MlflowClient()
        tags = {"model_id": model_id, "app_version": version()[0],
                **{f"eval_{k}": str(v) for k, v in scores.items() if v is not None}}
        existing = [mv for mv in client.search_model_versions(f"name='{REGISTERED_NAME}'")
                    if mv.tags.get("model_id") == model_id]
        if existing:
            number = existing[0].version
            for k, v in tags.items():
                client.set_model_version_tag(REGISTERED_NAME, number, k, v)
        else:
            number = mlflow.register_model(f"models:/{model_id}", REGISTERED_NAME,
                                           tags=tags).version
        client.set_registered_model_alias(REGISTERED_NAME, CANDIDATE, number)
        return str(number)
    except Exception as e:  # noqa: BLE001
        log.warning("mlflow registration failed: %s", e)
        return None


def _set_project_version(number: str) -> None:
    """Keep pyproject.toml's version in step with the release (2 -> 2.0.0, 2.1 -> 2.1.0)."""
    import re

    parts = (number.split(".") + ["0", "0"])[:3]
    py = ROOT / "pyproject.toml"
    text = re.sub(r'^version = ".*"$', f'version = "{".".join(parts)}"', py.read_text(),
                  count=1, flags=re.M)
    py.write_text(text)


if __name__ == "__main__":
    # python -m automind.versioning                 show the running configuration's name
    # python -m automind.versioning release 2       record it as Version2
    if sys.argv[1:2] == ["release"] and len(sys.argv) == 3:
        try:
            fp = cut_release(sys.argv[2])
        except ValueError as e:
            sys.exit(str(e))
        _set_project_version(sys.argv[2])
        print(f"automind-Version{sys.argv[2]} = {fp}  (releases.json, pyproject.toml)")
    elif len(sys.argv) == 1:
        name, cfg = version()
        print(name, cfg["fingerprint"], cfg["git_commit"])
    else:
        sys.exit("usage: python -m automind.versioning [release <number>]")
