import pytest

from automind import config, versioning


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(versioning, "RELEASES_FILE", tmp_path / "releases.json")

    def set_(**env: str) -> tuple[str, dict]:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        config.get_settings.cache_clear()
        versioning.version.cache_clear()
        return versioning.version()
    yield set_
    config.get_settings.cache_clear()
    versioning.version.cache_clear()


def test_version_records_what_changes_answers(fresh):
    name, cfg = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    assert name == f"automind-dev-{cfg['fingerprint']}" and len(cfg["fingerprint"]) == 8
    assert cfg["model_generation"] == "gpt-4.1-mini"
    assert cfg["prompt_router"] == "v3" and cfg["prompt_answer"] == "v2"   # the pinned version
    assert {"use_reranker", "rerank_top_n", "embedding_model", "git_commit",
            "code_hash"} <= cfg.keys()


def test_same_config_same_version_and_any_change_makes_a_new_one(fresh):
    a, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    b, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    c, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4o-mini-2024-07-18")
    d, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini", RERANK_TOP_N="5")
    assert a == b
    assert len({a, c, d}) == 3


def test_run_carries_the_version():
    from automind.agentops.tracer import Run

    run = Run(endpoint="eval", question="q", app_version="automind-1a2b3c4d")
    assert run.summary()["app_version"] == "automind-1a2b3c4d"


def test_code_hash_reads_files_and_ignores_caches(tmp_path):
    (tmp_path / "src" / "pkg" / "__pycache__").mkdir(parents=True)
    (tmp_path / "prompts").mkdir()
    (tmp_path / "src" / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "prompts" / "answer.v1.yaml").write_text("system: hi\n")
    base = versioning.code_hash(tmp_path)

    (tmp_path / "src" / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"junk")
    (tmp_path / "src" / "pkg" / "b.pyc").write_bytes(b"junk")
    assert versioning.code_hash(tmp_path) == base          # caches are not code

    (tmp_path / "prompts" / "answer.v1.yaml").write_text("system: hello\n")
    assert versioning.code_hash(tmp_path) != base          # a prompt edit is


def test_version_ignores_git_commit_but_records_it(fresh, monkeypatch):
    """An image has no .git: GIT_SHA records the commit, and the version still matches the Mac."""
    monkeypatch.setattr(versioning, "_git", lambda *a: "")
    a, cfg_a = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    assert cfg_a["git_commit"] == "unknown"
    b, cfg_b = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini", GIT_SHA="092ee0a")
    assert cfg_b["git_commit"] == "092ee0a"
    assert a == b


def test_code_change_makes_a_new_version(fresh, monkeypatch):
    a, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    monkeypatch.setattr(versioning, "code_hash", lambda root=versioning.ROOT: "deadbeef")
    b, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    assert a != b


def test_release_names():
    rel = {"1": "aaaaaaaa", "2": "bbbbbbbb", "10": "cccccccc"}
    assert versioning.release_name("bbbbbbbb", rel) == "automind-Version2"
    # numeric order, not text: 10 is the latest
    assert versioning.release_name("dddddddd", rel) == "automind-Version10-dev-dddddddd"
    assert versioning.release_name("dddddddd", {}) == "automind-dev-dddddddd"


def test_cut_release_names_the_running_configuration(fresh):
    name, cfg = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    assert name.startswith("automind-dev-")
    assert versioning.cut_release("1") == cfg["fingerprint"]
    assert versioning.cut_release("1") == cfg["fingerprint"]     # re-recording is a no-op
    name, cfg = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini")
    assert name == "automind-Version1" and cfg["release"] == "Version1"

    # a change after the release is named after it, never as it
    name, _ = fresh(LLM_PROVIDER="openai", OPENAI_MODEL="gpt-4.1-mini", RERANK_TOP_N="5")
    assert name.startswith("automind-Version1-dev-")
    with pytest.raises(ValueError, match="already records"):
        versioning.cut_release("1")
    with pytest.raises(ValueError, match="numbers"):
        versioning.cut_release("v2")
