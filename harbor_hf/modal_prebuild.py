"""Build every Modal image a run needs before the trials start (SANDBOX_BACKEND=modal).

    python -m harbor_hf.modal_prebuild <task_root> <task>... [--app NAME] [--concurrency 8] [--out FILE]

Without this, the first trials of each task would build the same image concurrently. Images
are built exactly as harbor_hf.modal_env builds them (same Dockerfile and context, so the
sandboxes hit Modal's cache): environment/ for the agent (and ``verifier_image = "task"``
graders) and tests/Dockerfile for graders that have one. Prints one PREBUILD line per image
with its build time (a cached image takes a few seconds) and writes them as JSON to --out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from harbor_hf import modal_env


def images(root: Path, tasks: list[str]) -> list[tuple[str, str, Path]]:
    out = []
    for t in tasks:
        out.append((t, "task", root / t / "environment"))
        tests = root / t / "tests"
        if (tests / "Dockerfile").exists() or modal_env.task_image_context(tests) is not None:
            out.append((t, "verifier", tests))  # own Dockerfile, or task image + /tests
    return out


async def build_all(root: Path, tasks: list[str], app_name: str, concurrency: int) -> list[dict]:
    from modal import App

    app = await App.lookup.aio(name=app_name, create_if_missing=True)
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def one(task: str, kind: str, env_dir: Path) -> None:
        async with sem:
            t0 = time.monotonic()
            rec = {"task": task, "kind": kind}
            try:
                img = modal_env.image_for(env_dir)
                await img.build.aio(app)
                rec.update(ok=True, image_id=img.object_id)
            except Exception as e:  # noqa: BLE001 - report and let the trial retry the build
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
            rec["seconds"] = round(time.monotonic() - t0, 1)
            results.append(rec)
            print(f"PREBUILD {task} {kind} {'ok' if rec['ok'] else 'FAILED'} {rec['seconds']}s"
                  + ("" if rec["ok"] else f" {rec['error']}"), flush=True)

    await asyncio.gather(*(one(*x) for x in images(root, tasks)))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--app", default="harbor-hf-jobs")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    res = asyncio.run(build_all(a.root, a.tasks, a.app, a.concurrency))
    failed = [r for r in res if not r["ok"]]
    print(f"PREBUILD done: {len(res) - len(failed)}/{len(res)} images in {time.monotonic() - t0:.0f}s", flush=True)
    if a.out:
        a.out.write_text(json.dumps(sorted(res, key=lambda r: (r["task"], r["kind"])), indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
