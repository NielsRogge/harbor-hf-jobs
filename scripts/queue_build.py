"""Build local queue specs by capturing launch_job.sh with a stand-in hf executable."""

import json
import os
import subprocess
import sys
import tempfile
from math import ceil
from pathlib import Path

from scripts.queue_suites import DEFER_KEYS, LAST_ROWS, OFF_KEYS, OFF_QUEUE, ROWS, SUITES, parse_settings

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "harbor_hf" / "benchmarks" / "subsets"

FAKE_HF = r"""#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
if a[:2] != ["jobs", "run"]:
    sys.exit(0)
a = a[2:]; spec = {"env": {}, "labels": {}, "expose": []}; pos = []; i = 0
while i < len(a):
    x = a[i]
    if x == "--detach": i += 1; continue
    if x in ("--flavor", "--timeout", "--namespace"): spec[x[2:]] = a[i + 1]; i += 2; continue
    if x == "--label": k, v = a[i + 1].split("=", 1); spec["labels"][k] = v; i += 2; continue
    if x == "--expose": spec["expose"].append(int(a[i + 1])); i += 2; continue
    if x == "--secrets-file":
        spec["secrets"] = sorted(l.split("=", 1)[0] for l in open(a[i + 1]) if "=" in l); i += 2; continue
    if x in ("-e", "--env"): k, v = a[i + 1].split("=", 1); spec["env"][k] = v; i += 2; continue
    if x == "--env-file":
        for l in open(a[i + 1]).read().splitlines():
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1); spec["env"][k] = v
        i += 2; continue
    pos = a[i:]; break
spec["image"], spec["command"] = pos[0], pos[1:]
with open(os.environ["GPU_QUEUE_CAPTURE"], "a") as f:
    f.write(json.dumps(spec) + "\n")
print("captured huggingface/000000000000000000000000")
"""


# Rows under 5% on a benchmark's first attempt: their remaining jobs on it go to the end of the queue (user, 2026-12-23).
DEFERRED = json.loads((ROOT / "harbor_hf/benchmarks/deferred_low.json").read_text())


# Per-slot context each engine serves when the row doesn't set it (scripts/serve_*.sh defaults).
_ENGINE_CTX = (("GGUF_REPO", "LLAMA_CTX", 262144), ("EXL3_MODEL", "TABBY_CTX", 262144),
               ("VLLM_MODEL", "VLLM_MAX_LEN", 262144), ("FERMION_MODEL", "FERMION_CTX", 131072),
               ("BASALT_MODEL", "BASALT_CTX", 262144), ("STRATA_MODEL", "STRATA_CTX", 262144))
FERMION_MAX_NEW = 32768  # scripts/serve_fermion.sh --max-new-ceiling: the server clamps every request's max_tokens to it


def _tokens(v: str) -> int:
    v = str(v).strip().lower()
    return int(float(v[:-1]) * 1024) if v.endswith("k") else int(v)


def slot_context(env: dict) -> int | None:
    """Context one conversation gets on the row's own server (per llama.cpp slot, TabbyAPI or vLLM sequence), None for API
    rows and engines without a known per-slot setting (SGLang, an external MODEL_BASE_URL)."""
    if env.get("MODEL_BASE_URL"):
        return None
    for model_var, ctx_var, default in _ENGINE_CTX:
        if env.get(model_var):
            return _tokens(env.get(ctx_var) or default)
    return None


def fit_pi_max_tokens(env: dict) -> dict:
    """PI_MAX_TOKENS no larger than the row's per-slot context (and Pi's own window), so a local row never asks for a reply
    its server cannot hold; Fermion also under its server-side ceiling. Rows without PI_MAX_TOKENS are unchanged. Pi 1.10.0
    also clamps each call to contextWindow - input - margin, so the reply room shrinks as the conversation grows."""
    if not env.get("PI_MAX_TOKENS"):
        return env
    caps = [int(env["PI_MAX_TOKENS"])]
    if (ctx := slot_context(env)) is not None:
        caps.append(ctx)
    if env.get("PI_CONTEXT_WINDOW"):
        caps.append(int(env["PI_CONTEXT_WINDOW"]))
    if env.get("FERMION_MODEL"):
        caps.append(FERMION_MAX_NEW)
    return dict(env, PI_MAX_TOKENS=str(min(caps)))


def _bench(cfg: dict) -> str | None:
    if str(cfg.get("subset") or "").startswith("terminal-bench-4.1"):
        return "tb41"
    return "deepswe" if "BENCHMARK=deep-swe" in str(cfg.get("env") or "") else None


def plan_parts(suite, cfg, *, only=(), tasks=None, row_tasks=None, fix=None, fine=(), fine_part=15):
    """Yield the model, settings, queue key suffix, job name and tasks in launch order."""
    for key, settings, parts in cfg.get("rows", ROWS):
        if only and key not in only:
            continue
        selected = tasks
        name = f"{cfg.get('job_prefix', suite)}-{key}"  # job_prefix: jobs named as another suite's (e.g. rep2-deepswe-pi)
        if row_tasks is not None:
            selected = row_tasks.get(key)
            if not selected:
                continue
            parts = max(parts, ceil(len(selected) / cfg["max_part"]))
            # Only change the split of rows with no job launched yet.
            if key in fine:
                parts = max(parts, ceil(len(selected) / fine_part))
        if fix is not None:
            selected = fix.get(key)
            if not selected:
                continue
            parts = ceil(len(selected) / cfg["max_part"]) if cfg.get("max_part") else 1
            name = f"{cfg.get('fix_prefix', 'deepswe40-pi')}-{key}-fix"
            if cfg.get("split_domains"):  # AutomationBench: one job per domain (<domain>.<task>), in the order they come
                doms = list(dict.fromkeys(t.split(".")[0] for t in selected))
                groups = [[t for t in selected if t.split(".")[0] == d] for d in doms]
                assert all(len(g) <= cfg.get("max_part", 50) for g in groups), "a domain over max_part"
                for i, g in enumerate(groups):
                    suffix = f"-{i + 1}" if len(groups) > 1 else ""
                    yield key, settings, key + suffix, name + suffix, g
                continue
        # fix_part: number of the first part, for a second fix run that must be read after an earlier one's parts
        # (<prefix>-<row>-fix-1..4 -> -5); numbered even when there is one part.
        first = cfg.get("fix_part", 1) if fix is not None else 1
        for i in range(parts):
            suffix = f"-{i + first}" if parts > 1 or first > 1 else ""
            part = selected if selected is None or parts == 1 else selected[i::parts]
            yield key, settings, key + suffix, name + suffix, part


def build(suite: str, only: list[str], queue_dir: Path, namespace: str) -> None:
    cfg = SUITES[suite]
    # subset None: the profile's default tasks (all of them); TASKS is not set.
    tasks = [t for t in (SUBSETS / cfg["subset"]).read_text().split() if t] if cfg.get("subset") else None
    fix = json.loads(Path(os.environ["FIX_TASKS"]).read_text()) if cfg.get("fix") else None
    row_tasks = json.loads(Path(os.environ["ROW_TASKS"]).read_text()) if cfg.get("row_tasks") else None
    fine = []
    if row_tasks is not None and os.environ.get("FINE_ROWS"):
        fine = json.loads(Path(os.environ["FINE_ROWS"]).read_text()).get(suite, [])
    plan = plan_parts(suite, cfg, only=only, tasks=tasks, row_tasks=row_tasks, fix=fix,
                      fine=fine, fine_part=int(os.environ.get("FINE_PART", 15)) if fine else 15)
    suite_env = parse_settings(cfg["env"])
    specs = []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "hf").write_text(FAKE_HF)
        os.chmod(Path(tmp) / "hf", 0o755)
        cap = Path(tmp) / "cap.jsonl"
        for key, settings, spec_key, job_name, part in plan:
            base = {k: os.environ[k] for k in ("HOME", "HF_HOME", "HF_TOKEN") if k in os.environ}
            env = dict(base, **suite_env, **parse_settings(settings),
                       **({"TASKS": ",".join(part)} if part is not None else {}),
                       JOB_NAME=job_name,
                       HF_BILL_TO="huggingface", HF_JOBS_NAMESPACE=namespace,
                       PATH=f"{tmp}:{os.environ['PATH']}", GPU_QUEUE_CAPTURE=str(cap))
            env = fit_pi_max_tokens(env)
            assert env["TRACES_REPO"].startswith("OpenEvals/"), env["TRACES_REPO"]
            cap.write_text("")
            r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            lines = cap.read_text().splitlines()
            if r.returncode or len(lines) != 1:
                sys.exit(f"{key}: launch_job.sh failed\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            spec = json.loads(lines[0])
            spec["key"] = spec_key
            spec["labels"]["queue"] = f"{suite}__{spec['key']}"
            spec["priority"] = bool(cfg.get("priority")) and not key.startswith(LAST_ROWS)
            # defer (suite option): every spec of the suite only takes GPUs that nothing else waits for.
            spec["defer"] = (bool(cfg.get("defer")) or key in DEFERRED.get(_bench(cfg), {}) or key.startswith(LAST_ROWS)
                             or spec["labels"]["queue"] in DEFER_KEYS)  # DEFER_KEYS: deferred by queue key, with a reason
            if cfg.get("fill"):  # H200 filler: deferred, but ahead of the RTX spill onto H200 (gpu_queue.cycle)
                assert spec["defer"], suite
                spec["fill"] = True
            if key.startswith(OFF_QUEUE) or spec["labels"]["queue"] in OFF_KEYS:
                spec["off"] = True  # never launched (gpu_queue state "off"); kept so the boards still read the row
            if cfg.get("diagnostic"):  # no board reads it: crashed tasks are not worth a rerun (scripts/auto_rerun.py)
                spec["auto_rerun"] = False
            specs.append(spec)
            print(spec["key"], spec.get("flavor"), len(part) if part is not None else "all", "tasks")
    queue_dir.mkdir(exist_ok=True)
    out = queue_dir / f"{suite}.json"
    old = json.loads(out.read_text()) if out.exists() and only else []
    replaced = {spec["key"] for spec in specs}
    keep = [s for s in old if s["key"] not in replaced]
    out.write_text(json.dumps(keep + specs, indent=1))
    print("wrote", out, len(keep + specs), "specs")
