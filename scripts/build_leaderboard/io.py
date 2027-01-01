"""Read one revision of a traces dataset and write local leaderboard JSON."""

import datetime
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harbor_hf import grading

SPACE = "OpenEvals/local-llm-leaderboard"


class Results:
    """A local results directory or the results/ files at a single Hub commit."""

    def __init__(self, repo: str, as_of: datetime.datetime | None = None, local: Path | None = None):
        self.repo = repo
        self.revision = None
        self._paths: dict[str, Path] = {}
        if local is not None:
            self._paths = {p.stem: p for p in local.glob("*.json") if p.is_file()}
            self.have = set(self._paths)
            return

        from huggingface_hub import HfApi, RepoFile
        from huggingface_hub.errors import RemoteEntryNotFoundError

        api = HfApi()
        if as_of:
            commits = (c for c in api.list_repo_commits(repo, repo_type="dataset") if c.created_at <= as_of)
            commit = max(commits, key=lambda c: c.created_at, default=None)
            if commit is None:
                raise SystemExit(f"{repo} has no commit at or before {as_of}")
            self.revision = commit.commit_id
        else:
            self.revision = api.dataset_info(repo, expand=["sha"]).sha
        if not self.revision:
            raise RuntimeError(f"Could not resolve a revision for {repo}")

        # Trace archives can dwarf the summaries. Only list the flat results directory.
        try:
            files = api.list_repo_tree(repo, path_in_repo="results", repo_type="dataset", revision=self.revision)
            self.have = {Path(f.path).stem for f in files if isinstance(f, RepoFile) and f.path.endswith(".json")}
        except RemoteEntryNotFoundError:
            self.have = set()  # No trial has finished yet.

    def fetch(self, runs: set[str]) -> None:
        """Download only the selected summaries, reusing cached files at this commit."""
        if missing := runs - self.have:
            raise FileNotFoundError(f"{self.repo}: missing results for {sorted(missing)}")
        pending = sorted(runs - self._paths.keys())
        if not pending:
            return

        from huggingface_hub import hf_hub_download

        def download(run: str) -> Path:
            return Path(hf_hub_download(self.repo, f"results/{run}.json", repo_type="dataset", revision=self.revision))

        with ThreadPoolExecutor(max_workers=8) as pool:
            self._paths.update(zip(pending, pool.map(download, pending), strict=True))

    def tasks(self, run: str) -> dict[str, dict]:
        return json.loads(self._paths[run].read_text(encoding="utf-8"))["tasks"]

    def field(self, run: str, key: str, default=None):
        """A top-level field of results/<run>.json (e.g. pi_max_tokens), or default."""
        return json.loads(self._paths[run].read_text(encoding="utf-8")).get(key, default)

    def rewards(self, run: str) -> dict[str, list[float]]:
        """Verifier rewards only, for PLE and the historical zero-filled index."""
        return {t: [x for x in v.get("rewards") or [] if x is not None] for t, v in self.tasks(run).items()}

    def grade(self, attempts: list[list[str]], ids: list[str], *, min_repeat: int = 0) -> grading.Row:
        entries = [[grading.drop_server_errors(run, self.tasks(run)) for run in runs] for runs in attempts]
        return grading.grade_runs(entries, ids, min_repeat=min_repeat)


def updated() -> dict[str, str]:
    now = datetime.datetime.now(datetime.timezone.utc)
    return {"label": "updated", "value": now.strftime("%Y-%m-%d %H:%M UTC")}


def write_json(path: str | Path, data: dict) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=1, ensure_ascii=False)
        out.write("\n")
