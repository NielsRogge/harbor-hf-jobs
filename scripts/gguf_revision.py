"""Pin and record the exact GGUF weights a run serves (scripts/serve_llama.sh).

    python3 scripts/gguf_revision.py resolve <repo>
        prints the repo's current commit sha; serve_llama.sh downloads every file at that commit.
    python3 scripts/gguf_revision.py record <repo> <revision> <model_dir> <out.json>
        writes {repo, revision, resolved_at, files: [{path, size, sha256, last_commit, last_modified}]}
        for every file downloaded into <model_dir>: the LFS sha256 of each file at <revision> and the
        last commit that changed it. harbor_hf.live copies this into results/<job>.json as
        "model_revision" (env MODEL_REVISION_FILE), so the leaderboard can later tell whether a
        quant's files changed since its eval (compare sha256 with the repo's current file).

Failures never stop a run: resolve prints nothing (the download then uses the default branch),
record writes {"repo", "revision", "error"}.
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi


def resolve(repo: str) -> None:
    try:
        print(HfApi().model_info(repo).sha or "")
    except Exception as e:  # noqa: BLE001
        print(f"gguf_revision: could not resolve {repo}: {e}", file=sys.stderr)


def record(repo: str, revision: str, model_dir: str, out: str) -> None:
    root = Path(model_dir)
    data = {"repo": repo, "revision": revision or None,
            "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        local = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                       if (p.is_file() or p.is_symlink()) and ".cache" not in p.relative_to(root).parts)
        # serve_llama.sh renames *.gguf_file to *.gguf after download: ask for both names.
        want = sorted({c for f in local for c in (f, f + "_file" if f.endswith(".gguf") else f)})
        infos = HfApi().get_paths_info(repo, want, revision=revision or None, expand=True)
        files = []
        for i in infos:
            if getattr(i, "lfs", None) is None and not hasattr(i, "size"):
                continue  # a folder
            lc = getattr(i, "last_commit", None)
            files.append({"path": i.path, "size": getattr(i, "size", None),
                          "sha256": i.lfs.sha256 if getattr(i, "lfs", None) else None,
                          "blob_id": getattr(i, "blob_id", None),
                          "last_commit": getattr(lc, "oid", None),
                          "last_modified": lc.date.isoformat() if lc and getattr(lc, "date", None) else None})
        data["files"] = sorted(files, key=lambda f: f["path"])
    except Exception as e:  # noqa: BLE001
        data["error"] = f"{type(e).__name__}: {e}"
    Path(out).write_text(json.dumps(data, indent=2))
    print("MODEL_REVISION " + json.dumps({k: data.get(k) for k in ("repo", "revision")}
                                         | {"files": len(data.get("files", [])), "error": data.get("error")}))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"resolve": resolve, "record": record}[cmd](*args)
