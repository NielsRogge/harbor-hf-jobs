"""Offline checks for leaderboard data access, model links and file format."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from huggingface_hub import RepoFile

from scripts import build_ple_json as ple
from scripts.build_leaderboard.io import Results, write_json


def test_pinned_downloads(tmp_path):
    def day(d):
        return datetime(2026, 12, d, tzinfo=timezone.utc)

    source = tmp_path / "a.json"
    source.write_text(json.dumps({"tasks": {"t": {"rewards": [1.0]}}}))
    with patch("huggingface_hub.HfApi") as client, patch("huggingface_hub.hf_hub_download", return_value=str(source)) as dl:
        api = client.return_value
        api.list_repo_commits.return_value = [
            SimpleNamespace(commit_id=c, created_at=day(d)) for c, d in (("new", 23), ("mid", 22), ("old", 20))
        ]
        api.list_repo_tree.return_value = [
            RepoFile(path=f"results/{f}", size=1, oid="abc") for f in ("a.json", "unused.json", "README.md")
        ]
        results = Results("repo", as_of=day(22))
        assert results.have == {"a", "unused"}
        assert results.revision == "mid"
        api.list_repo_tree.assert_called_once_with("repo", path_in_repo="results", repo_type="dataset", revision="mid")
        results.fetch({"a"})
        results.fetch({"a"})
        dl.assert_called_once_with("repo", "results/a.json", repo_type="dataset", revision="mid")
        assert results.rewards("a") == {"t": [1.0]}
        with pytest.raises(SystemExit, match="no commit"):
            Results("repo", as_of=day(19))


def test_latest_revision_and_missing_runs():
    with patch("huggingface_hub.HfApi") as client, patch("huggingface_hub.hf_hub_download") as dl:
        api = client.return_value
        api.dataset_info.return_value.sha = "current"
        api.list_repo_tree.return_value = []
        results = Results("repo")
        assert api.list_repo_tree.call_args.kwargs["revision"] == "current"
        results.fetch(set())
        with pytest.raises(FileNotFoundError, match="missing"):
            results.fetch({"missing"})
        dl.assert_not_called()


def test_json_format(tmp_path):
    path = tmp_path / "board.json"
    write_json(path, {"model": "5× timeout", "score": None})
    assert path.read_bytes() == '{\n "model": "5× timeout",\n "score": null\n}\n'.encode()


def test_ple_rerun_order_and_exact_api_names(tmp_path):
    def save(run, tasks):
        (tmp_path / f"{run}.json").write_text(json.dumps({"tasks": tasks}))

    prefix = "ple-unsloth-Qwen4-35B-A3B-GGUF-Q8_0"
    save(prefix + "-pi-20261218-073824-bb", {"0": {"rewards": [1]}, "1": {"rewards": []}})
    save(prefix + "-pi-20261218-073824-aa", {str(i): {"rewards": [0]} for i in range(27)})
    save(prefix + "-extra-pi-20261218-093824-cc", {"2": {"rewards": [1]}})
    save("ple-Qwen-Qwen4-35B-A3B-pi-20261218-073824-747579", {"0": {"rewards": [1]}})
    rows = {r["model"]: r for r in ple.build(tmp_path)["rows"]}
    row = rows["Qwen4 Q8_0 (llama.cpp, default)"]
    assert (row["ple_score"], row["ple_scored"], row["ple_run"]) == (3.7, 27, prefix)
    assert rows["Qwen4 FP8 (API, default)"]["ple_scored"] == 0
    assert rows["Qwen4 FP8 (API, high, Pi)"]["ple_scored"] == 1
    assert rows["Qwen4 FP8 (API, high, Pi)"]["ple_score"] is None
    assert "DeepSeek-V4.1-Flash FP8 (API, default)" in rows
    for quant in ("UD-Q2_K_XL", "UD-IQ2_XXS"):
        assert f"DeepSeek-V4.1-Flash {quant} (llama.cpp, default, 5× timeout)" in rows
    assert len(rows) == len(ple.ROWS)


def test_ple_hub_and_local_builds_agree(tmp_path):
    run = "ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-FP8-pi-20261218-093824-cc"
    path = tmp_path / f"{run}.json"
    path.write_text(json.dumps({"tasks": {"a": {"rewards": [1]}, "b": {"errors": [{"error": "AgentTimeoutError"}]}}}))
    with patch("huggingface_hub.HfApi") as client, patch("huggingface_hub.hf_hub_download", return_value=str(path)) as dl:
        local = ple.build(tmp_path)
        client.assert_not_called()
        api = client.return_value
        api.dataset_info.return_value.sha = "pinned"
        api.list_repo_tree.return_value = [
            RepoFile(path=f"results/{name}.json", size=1, oid="abc")
            for name in (run, "ple-unused-pi-20261218-093824-cc")
        ]
        remote = ple.build()
        dl.assert_called_once_with(ple.REPO, f"results/{run}.json", repo_type="dataset", revision="pinned")
    assert remote["rows"] == local["rows"]
    row, = [r for r in local["rows"] if r["ple_run"] == run.split("-pi-")[0]]
    assert row["model"] == "Qwen4 ThinkingCap FP8 (vLLM, high, Pi)"
    assert row["ple_scored"] == 1
