#!/usr/bin/env python3
"""Build tb21.json / tb41.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard):
the Terminal-Bench 2.1 and Terminal-Bench 4.1 leaderboards (Pi harness), one row per quant.

    python3 scripts/build_tb_json.py tb21 OUT.json [--no-jobs]
    python3 scripts/build_tb_json.py tb41 OUT.json [--no-jobs]

Rows: one per row key of the board's gpu_queue suites (queue/tb21-pi.json, queue/tb41-pi.json, ...),
whose runs are read from results/<run>.json in TRACES_REPO (default OpenEvals/terminal-bench-harbor-traces)
with harbor_hf.scoring. A row's `model` is the board's name for it ("Model Quant (engine, effort)", no
harness suffix: every run here is Pi); `deepswe_model` is the results.json row of the same quant on the
DeepSWE board (its Pi row where there is one), which the page links it to; rows without one (new models)
carry everything the page needs (org, family, quant, engine, precision, serving, repo).

Terminal-Bench 2.1 (terminal-bench-2-1, 89 tasks at 3e235df, Pi 1.10.0, 1 attempt, 2.5x time limits):
  install-windows-3.11 is left out (it could not start before 2026-12-19 10:00 UTC: a sandbox label bug),
  so the score is the mean reward over the graded ones of the other 88 tasks x100. Per task the last
  run that scored it wins (tb21-pi-<row>, then its -fix rerun). Under 85 of 88 scored, or with a run still
  going, a row has no score yet (tb21_score null; the page lists it as running).
Terminal-Bench 4.1 (terminal-bench v4.1.0, the 50-task subset, Pi 1.10.0, 1x time limits): two attempts,
  tb41-pv-<row> and tb41-pv2-<row>; per task the mean reward over its finished attempts (1 or 2), then
  the mean over the graded tasks x100. A row is published once its first attempt
  is done (>= 48/50 scored and not running); its score moves as the second attempt lands.
What counts (harbor_hf.grading): a trial without a reward scores 0 if the model ran out of time, context or
  output; any other missing reward is an infrastructure failure, left out of the mean and shown as coverage:
  <board>_graded_tasks (= <board>_scored), _unscored_tasks, _infra_errors, _agent_timeouts.
Interval: <board>_ci_low/_ci_high, a 95% t-interval of the mean over the row's n graded tasks
  (mean +/- t(0.975, n-1) * sd / sqrt(n) of the per-task rewards), x100.

Without --no-jobs, lists the HF Jobs of namespace huggingface (read only, ~2 min) to tell running runs.
"""
import argparse, datetime, json, os, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf.run_index import RunIndex  # noqa: E402
from harbor_hf import benchmark, grading, models, scoring  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/terminal-bench-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO
SPACE = "OpenEvals/local-llm-leaderboard"

BOARDS = {
    "tb21": dict(benchmark="terminal-bench-2-1", exclude=["install-windows-3.11"], total=88, min_scored=85,
                 suites=["tb21-pi", "tb21-pi-fix", "tb21-pilot2-pi", "new2-tb21-pi", "nemo-tb21-pi", "mag-tb21-pi",
                            "metanv-tb21-pi", "n3nemo-tb21-pi", "lfm3-tb21-pi", "glm-tb21-pi", "ac2-tb21-pi", "n3-tb21-pi",
                            "apiglm-tb21-pi", "xh-tb21-pi", "nanb-tb21-pi", "req-tb21-pi", "nanbf16-tb21-pi", "nemogt-tb21-pi", "puli15-tb21-pi", "hy41-tb21-pi"],
                 runs=lambda k: [f"tb21-pi-{k}", f"tb21-pi-{k}-fix"], r2=None,
                 # Rows a rerun replaced on this board (and in the index, which reads this board's rows): NemoChonk Unsloth
                 # quants rerun with the GGUF's own chat template (nemo-q8-gt / nemo-q4-gt, published 2026-12-25); the
                 # earlier runs used a template that dropped earlier reasoning.
                 retired={"nemo-q8", "nemo-q4"}),
    "tb41": dict(benchmark="terminal-bench", subset="terminal-bench-4.1-50.txt", total=50, min_scored=48,
                 # tb41-pv / tb41-pv2: the runs with the unconfined verifier (2026-12-19); tb41-pi / tb41-pi-r2
                 # graded with the confined one (localhost blocked) and are not used.
                 suites=["tb41-pv", "new2-tb41-pi", "nemo-tb41-pi", "nemo-tb41-max", "mag-tb41-pi", "tb41-1m",
                            "n3nemo-tb41-pi", "nemogt-tb41-pi", "hy41-tb41-pi"],
                 # tb41-1m: DeepSeek API with a 1M window and 250k max output per response (user, 2026-12-20), 2 attempts
                 runs=lambda k: [f"tb41-pv-{k}"], r2=lambda k: "tb41-1m-api-dsf-2" if k == "api-dsf-1m" else
                 f"nemo-tb41-max2-{k}" if k.endswith("-max") else f"tb41-pv2-{k}"),
}
# Row key prefix -> run-name prefix in the suites that don't use the plain one.
SUITE_PREFIX = {"tb21-pilot2-pi": "tb21-pilot2-pi-", "new2-tb21-pi": "new2-tb21-pi-", "nemo-tb21-pi": "nemo-tb21-pi-",
                "new2-tb41-pi": "new2-tb41-pi-", "nemo-tb41-pi": "nemo-tb41-pi-", "nemo-tb41-max": "nemo-tb41-max-",
                "mag-tb21-pi": "mag-tb21-pi-", "mag-tb41-pi": "mag-tb41-pi-",
                "metanv-tb21-pi": "metanv-tb21-pi-", "n3nemo-tb21-pi": "n3nemo-tb21-pi-", "n3nemo-tb41-pi": "n3nemo-tb41-pi-",
                "lfm3-tb21-pi": "lfm3-tb21-pi-", "glm-tb21-pi": "glm-tb21-pi-", "ac2-tb21-pi": "ac2-tb21-pi-",
                "n3-tb21-pi": "n3-tb21-pi-", "apiglm-tb21-pi": "apiglm-tb21-pi-", "xh-tb21-pi": "xh-tb21-pi-",
                "nanb-tb21-pi": "nanb-tb21-pi-", "req-tb21-pi": "req-tb21-pi-",
                "nanbf16-tb21-pi": "nanbf16-tb21-pi-", "nemogt-tb21-pi": "nemogt-tb21-pi-", "nemogt-tb41-pi": "nemogt-tb41-pi-",
                "puli15-tb21-pi": "puli15-tb21-pi-", "hy41-tb21-pi": "hy41-tb21-pi-", "hy41-tb41-pi": "hy41-tb41-pi-"}
# Suites whose rows go on the board one by one, as each is published (the others are not reviewed yet).
SUITE_ROWS = {"n3-tb21-pi": {"muse15-q5km", "muse15-q5kxl", "muse15gsq-iq3s", "muse15gsq-iq3xxs", "muse15gsq-iq2s", "muse15gsq-iq2xs",
                              "dsfgsq-iq1m", "dsfgsq-iq1s", "dsfgsq-iq2xxs"},
              "req-tb21-pi": {"tcap-nvfp4", "giga4-q8", "giga4-q4km"},
              "puli15-tb21-pi": set(),  # Loyal Puli 1.5: add "puli15" once its TB 2.1 run ends and is published
              "hy41-tb21-pi": set(), "hy41-tb41-pi": set()}  # Hy4.1-flash INT4: add "hy41f-int4" once each run ends

COUNTS = ("A trial without a reward counts 0 if the model ran out of time, context or output; after an infrastructure "
          "failure (sandbox, model server, verifier) the task is ungraded and left out of the mean.")
# Runs launched outside the queue files (the first Qwen4 TB 2.1 pilot run): suite -> [(key, job name, entry)].
EXTRA = {"tb41-1m": [("api-dsf-1m", "tb41-1m-api-dsf-1", {"key": "api-dsf-1m", "flavor": "cpu-basic",
         "env": {"MODEL_ID": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "PROVIDER": "inferact-vllm", "N_CONCURRENT": "16",
                 "JOB_NAME": "tb41-1m-api-dsf-1"}})],
         "tb21-pilot2-pi": [("qwen4-q8-0", "tb21-pilot2-pi-qwen4-q8-0", {"key": "qwen4-q8-0", "flavor": "rtx-pro-6000",
         "env": {"GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "GGUF_QUANT": "Q8_0", "N_CONCURRENT": "4"}})]}
# Row keys of the Qwen4 pilot suite (tb21-pilot2-pi-<key>) -> board row key.
PILOT_KEYS = {"qwen4-q8-0": "qwen4-q8", "qwen4-ud-q4-k-xl": "qwen4-q4", "qwen4-ud-iq1-s": "qwen4-iq1"}


def precision(quant):
    q = quant.upper()
    if "FP8" in q:
        return "FP8"
    if "FP4" in q:
        return "FP4"
    for bits in "8654321":
        if f"Q{bits}" in q:
            return f"{bits}-bit"
    return None


def serving(engine, flavor, env):
    n, gpu = re.fullmatch(r"(.+?)(?:x(\d+))?", flavor).groups()
    gpu = gpu or "1"
    gpu_name = {"h200": "H200", "rtx-pro-6000": "RTX PRO 6000"}.get(n, n)
    per_job = f" per job on {gpu}x {gpu_name}" if gpu != "1" else ""
    conc = env.get("N_CONCURRENT", "4")
    if engine == "llama.cpp":
        return f"llama.cpp on {gpu_name}, {conc} slots{per_job}"
    if engine == "vLLM":
        return f"vLLM on {gpu_name}, {conc} at a time{per_job}"
    if engine == "TabbyAPI":
        return f"TabbyAPI (ExLlamaV3) on {gpu_name}, {conc} at a time"
    prov = env.get("PROVIDER", "")
    return {"primeintellect": "PrimeIntellect via HF router", "modal": "Modal via HF router", "inferact-vllm": "inferact-vllm via HF Inference Providers"}.get(prov, f"{prov} via HF router")


def suite_entries(suite):
    """The suite's queue entries: queue/<suite>.json where it was built, else (a fresh clone: queue/ is not
    committed) the same rows from queue_suites.SUITES. Fix suites only rerun rows of the other suites."""
    f = ROOT / "queue" / f"{suite}.json"
    if f.exists():
        return json.loads(f.read_text())
    from scripts import queue_suites
    cfg = queue_suites.SUITES.get(suite)
    if cfg is None or cfg.get("fix"):
        return []
    out = []
    for key, settings, _ in cfg.get("rows", queue_suites.ROWS):
        env = queue_suites.parse_settings(settings)
        out.append({"key": key, "env": env, "flavor": env.get("JOB_FLAVOR", "cpu-basic" if "MODEL_ID" in env else "h200")})
    return out


# Rows whose run was split over parts (models.yaml `parts`, e.g. the DeepSeek GSQ-RCO rows of n3-tb21-pi: queue keys
# <row>-1..4, jobs <suite>-<row>-1..4): row key -> number of parts. queue_rows fills it; first_attempt_runs reads all parts.
PARTED = {}


def queue_rows(cfg):
    """(row key, first run name, queue entry) for every row of the board's suites, in queue order. A row split over
    parts is one row; its first run name is then the job name without the part number."""
    out, seen = [], set()
    for suite in cfg["suites"]:
        for e in suite_entries(suite) + [e for _, _, e in EXTRA.get(suite, [])]:
            key = PILOT_KEYS.get(e["key"], e["key"])
            m = re.match(r"(.+)-(\d+)$", key)
            parts = models.load().get(m.group(1), {}).get("parts", 1) if m else 1
            if parts > 1:
                key = m.group(1)
                if not (suite in SUITE_ROWS and key not in SUITE_ROWS[suite]):
                    PARTED[key] = parts
            if key in seen or key in cfg.get("retired", ()) or (suite in SUITE_ROWS and key not in SUITE_ROWS[suite]):
                continue
            seen.add(key)
            name = e["env"].get("JOB_NAME") or SUITE_PREFIX.get(suite, suite + "-") + e["key"]
            name = name.removesuffix("-fix")
            out.append((key, name[:-len(m.group(2)) - 1] if parts > 1 else name, e))
    return out


def first_attempt_runs(board, key, first):
    """Names of the runs that make up a row's first attempt, in scoring order (the last run that scored a task
    wins). Not every name exists for every row."""
    runs = [first] + [x for x in BOARDS[board]["runs"](key)[1:] if x != first]
    if first.startswith("tb21-pilot2-") or first.startswith(("new2-", "nemo-", "mag-", "metanv-", "n3nemo-", "lfm3-", "glm-", "ac2-", "n3-", "apiglm-", "xh-", "nanb-", "req-", "puli15-", "hy41-")):
        firsts = [f"{first}-{i}" for i in range(1, PARTED[key] + 1)] if key in PARTED else [first]
        runs = list(firsts)
        # 2026-12-24: unscored TB 2.1 tasks of these suites rerun as <first>-fix (gpu_queue <suite>-fix), read last.
        if "tb21" in first:
            runs += [f"{x}-fix" for x in firsts]
    if "tb21" in first:  # 2026-12-19 reruns (gpu_queue suite tb21-pi-fix2): tb21-pi2-<row>-fix, last
        runs += [f"tb21-pi{n}-{c}-fix" for n in (2, 3) for c in dict.fromkeys([first.split("-pi-", 1)[-1], key])]
        # 2026-12-23: trials Pi ended on a reply llama-server could not parse (gpu_queue suite peg-tb21-pi)
        runs += [f"peg-tb21-pi-{key}-fix"]
    if board == "tb41":  # server-error reruns (gpu_queue suite tb41-srv-fix), read after the first attempt
        cs = dict.fromkeys([first.split("-pi-", 1)[-1].removeprefix("tb41-pv-"), key])
        runs += [f"tb41-srv-{c}-fix" for c in cs]
        # 2026-12-21: first attempts killed by the 24h job limit; their unscored tasks rerun as
        # tb41-res-<row>-fix[-<n>] (gpu_queue suite tb41-res-fix).
        runs += [f"tb41-res-{c}-fix{n}" for c in cs for n in ("", "-1", "-2", "-3", "-4")]
        # 2026-12-21: tasks left unscored by sandbox deaths in rows' first attempts, rerun as tb41-pv-<row>-fix
        # (gpu_queue suite tb41-pv-fix).
        runs += [f"tb41-pv-{c}-fix" for c in cs]
    return runs


def describe(key, e):
    """The row's leaderboard fields: names from harbor_hf/models.yaml (`board`), serving from the queue entry."""
    env, flavor, b = e["env"], e.get("flavor", "h200"), models.board(key)
    if env.get("MODEL_ID"):
        engine, quant = "API", b.get("precision")
    elif env.get("VLLM_MODEL"):
        engine, quant = "vLLM", b.get("quant") or env["VLLM_MODEL"].rsplit("-", 1)[-1]
    elif env.get("EXL3_MODEL"):
        engine, quant = "TabbyAPI", "EXL3"
    else:
        engine, quant = "llama.cpp", b.get("quant") or env.get("GGUF_QUANT")
    label = b.get("label") or f"{b.get('name')} {quant}"
    # models.yaml first: queue/*.json written before 2026-12-24 say xhigh for rows that Pi ran at high (see tcap-fp8 there).
    effort = (models.load().get(key, {}).get("env", {}).get("REASONING_EFFORT") or env.get("REASONING_EFFORT") or ("max" if "_max.jinja" in env.get("LLAMA_CHAT_TEMPLATE", "") else "default"))
    # A label that already ends in the serving parenthetical, e.g. "... UD-Q8_K_XL (llama.cpp, GGUF template)", is the
    # row's whole name: append nothing (the effort goes inside it when not default) rather than a second "(engine, effort)".
    if label.endswith(")") and label.rsplit("(", 1)[-1].startswith(f"{engine},"):
        model = label if effort == "default" else f"{label[:-1]}, {effort})"
    else:
        model = f"{label} ({engine}, {effort})"
    r = {"model": model, "org": b.get("org"), "family": b.get("family"),
         "base_model": b.get("base_model"), "quant": quant, "engine": engine, "harness": "Pi",
         "reasoning_effort": effort, "precision": b.get("precision") or precision(quant or ""),
         "serving": serving(engine, flavor, env), "repo": b.get("repo") or models.repo(env) or models.repo(models.load().get(key, {}).get("env", {}))}
    assert all(r[k] for k in ("org", "family", "base_model", "precision", "repo")), \
        f"{key}: add its `board` fields to harbor_hf/models.yaml ({r})"
    # The DeepSWE board's row (results.json "model") of the same quant, where its name isn't this one: its Pi row where that
    # board has the quant with Pi (deepswe_pi), or another name (Muse is "Muse Glimmer 1.5" there, without "-30B").
    r["deepswe_model"] = b.get("deepswe_name") or (r["model"][:-1] + ", Pi)" if b.get("deepswe_pi") else r["model"])
    if engine == "vLLM":  # the page's "Minimum memory" card for a vLLM row (scripts/vllm_memory.py; results.json rows have it too)
        from scripts import vllm_memory
        r["vllm_mem"] = vllm_memory.memory(r["repo"], vllm_memory.uses_mtp(env.get("VLLM_ARGS")))
    return r


def running_jobs():
    from huggingface_hub import HfApi
    names = set()
    for j in HfApi().list_jobs(namespace="huggingface"):
        stage = str(getattr(j.status, "stage", j.status))
        if stage.split(".")[-1] in ("RUNNING", "SCHEDULING", "QUEUED"):
            env = getattr(j, "environment", None) or {}
            if env.get("JOB_NAME"):
                names.add(env["JOB_NAME"])
    return names


def present_runs():
    from huggingface_hub import HfApi
    return {f[len("results/"):-len(".json")] for f in HfApi().list_repo_files(REPO, repo_type="dataset")
            if f.startswith("results/") and f.endswith(".json")}


def build(board, running):
    cfg, p = BOARDS[board], board
    prof = benchmark.load(cfg["benchmark"])
    if cfg.get("subset"):
        subset = ROOT / "harbor_hf/benchmarks/subsets" / cfg["subset"]
        ids = [line.strip() for line in subset.read_text().splitlines() if line.strip()]
    else:
        ids = [t for t in prof.task_ids() if t not in cfg.get("exclude", [])]
    assert len(ids) == cfg["total"], (board, len(ids))
    have = present_runs()
    index = RunIndex(have)
    rows, changes = [], []
    for key, first, e in queue_rows(cfg):
        r = describe(key, e)
        runs = first_attempt_runs(board, key, first)
        runs = [x for x in runs if x in have]
        r2 = cfg["r2"](key) if cfg["r2"] else None
        r2 = r2 if r2 in have else None
        # 2026-12-21: jobs that hit the 24h limit were relaunched from scratch under the same run name, and the
        # relaunch's live sync replaced results/<run>.json. Each earlier job's last snapshot was restored from the
        # dataset history as results/<run>-seg<k>.json (scripts/tb41_segments.py); read them before the run itself.
        runs = [y for x in runs for y in index.with_segments(x)]
        r2runs = index.with_segments(r2) if r2 else []
        # 2026-12-24: unfinished tasks of cancelled second attempts rerun as <r2>-fix[-<n>] (gpu_queue tb41-pv2-rest), read last.
        r2runs += [x for x in [f"{r2}-fix"] + [f"{r2}-fix-{n}" for n in range(1, 6)] if r2 and x in have]
        if not runs:
            r.update({f"{p}_score": None, f"{p}_scored": 0, f"{p}_total": cfg["total"], f"{p}_runs": [], f"{p}_status": "queued",
                      **{f"{p}_{k}": v for k, v in grading.Row(ids, {}).fields().items()}})
            rows.append(r)
            continue
        # attempt 1: last run that graded a task wins; with a second attempt, the mean over the attempts that graded it
        g = scoring.grade_row(REPO, [runs, r2runs] if r2 else [runs], ids)
        first_scores = g.attempts[0]
        # attempt-1 mean over the tasks it scored (x100): gpu_queue defers later attempts of rows under 5 (2026-12-23)
        r[f"{p}_r1_mean"] = round(100 * statistics.mean(first_scores.values()), 1) if first_scores else None
        live = [x for x in runs if x in running]
        # A -fix rerun of a row already scored keeps the row on the board (tb21_status rerunning), its tasks
        # re-graded as the rerun lands; a base run still going holds the row back.
        base_live = [x for x in live if not re.search(r"-fix(-\d+)?$", x)]
        ok = len(first_scores) >= cfg["min_scored"] and not base_live
        r.update({f"{p}_score": None, f"{p}_scored": g.graded, f"{p}_total": cfg["total"], f"{p}_runs": runs + r2runs,
                  **{f"{p}_{k}": v for k, v in g.fields().items()}})
        if board == "tb41":
            r2n = sum(1 for rw in g.per_task.values() if len(rw) > 1)
            r.update(tb41_attempts=2 if r2n else 1, tb41_scored_r1=len(first_scores), tb41_scored_r2=r2n,
                     tb41_r2_running=bool(r2 and r2 in running))
        # running: a run of the row is still going; incomplete: finished under the minimum (trials to rerun)
        r[f"{p}_status"] = ("rerunning" if live else "done") if ok else "running" if live else "incomplete"
        if ok:
            m, lo, hi = g.interval()
            r.update({f"{p}_score": round(100 * m, 1), f"{p}_ci_low": round(100 * lo, 1), f"{p}_ci_high": round(100 * hi, 1)})
            old = round(g.zero_filled_score, 1)
            if old != r[f"{p}_score"]:
                changes.append((r["model"], old, r[f"{p}_score"], g))
        rows.append(r)
    rows.sort(key=lambda r: (r[f"{p}_score"] is None, -(r[f"{p}_score"] or 0), -r[f"{p}_scored"]))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if board == "tb21":
        build_txt = (f"Terminal-Bench 2.1 (harborframework/terminal-bench-2.1 @ 3e235df), Pi 1.10.0 harness, 1 attempt per task, "
                     f"262,144-token context, 2.5x time limits. install-windows-3.11 is left out for every row (it could not start "
                     f"before 2026-12-19 10:00 UTC: a sandbox label bug), so the score is the mean reward over the other 88 tasks x100, "
                     f"each row over its graded tasks ({p}_graded_tasks). {COUNTS} Per task the last run that scored it wins (tb21-pi-<row>, then its -fix reruns; tb21_status rerunning while a "
                     f"rerun of some tasks is still going, the score moving as it lands). "
                     f"Under {cfg['min_scored']} of 88 tasks scored, or with a run still going, a row has no score yet (tb21_score null; "
                     f"tb21_status running while a run is going, incomplete once finished short of {cfg['min_scored']}).")
    else:
        build_txt = ("Terminal-Bench 4.1 (harborframework/terminal-bench v4.1.0), a fixed 50-task subset "
                     "(harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt), Pi 1.10.0 harness, 262,144-token context, 1x time "
                     "limits. Up to two attempts per task (tb41-pi-<row> and tb41-pi-r2-<row>): per task the mean reward over its "
                     "finished attempts (1 or 2; tb41_attempts says which), then the mean over the row's graded tasks x100 "
                     f"(tb41_graded_tasks of 50). {COUNTS} A row is published once its first attempt is done (at least 48 of 50 tasks scored, job "
                     "finished; before that tb41_score is null and tb41_status running, or incomplete for a finished first attempt "
                     "under 48); its score moves as the second attempt lands (tb41_scored_r2 tasks have both). Earlier TB 4.1 runs "
                     "with other harnesses (terminus-2, mini-swe-agent) are not on this board. Trials whose session ended on a model-server "
                     "error (llama-server crashed, a 502 from the job) are not counted: they are listed in "
                     "harbor_hf/benchmarks/server_error_trials.json and rerun as tb41-srv-<row>-fix, read after the first attempt. "
                     "First attempts killed by the 24h job limit have their unscored tasks rerun as tb41-res-<row>-fix[-<n>], and tasks "
                     "a first attempt left unscored (sandbox deaths) as tb41-pv-<row>-fix.")
    meta = [
        {"label": "build", "value": build_txt + f" From the results/<run>.json files in {REPO}. Built by scripts/build_tb_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": f"{p}_ci_low/{p}_ci_high: 95% t-interval of the mean over the row's n graded tasks (mean ± t(0.975, n-1) × sd/√n of the per-task rewards), ×100."},
        {"label": "coverage", "value": f"{p}_graded_tasks of {p}_total tasks have a grade; {p}_unscored_tasks have none, {p}_infra_errors of them after an infrastructure failure (the rest never finished a trial); {p}_agent_timeouts graded tasks count 0 because the model hit its time, context or output limit before a verifier could grade it."},
        {"label": "rows", "value": "model: the board's name for the quant (every run is Pi); deepswe_model: the DeepSWE board's row (results.json) of the same quant, its Pi run where there is one; org, family, base_model, quant, engine, precision, serving and repo make each row self-contained."},
        {"label": "updated", "value": now},
    ]
    return {"rows": rows, "meta": meta}, changes


def check_links(data):
    from huggingface_hub import hf_hub_download
    try:
        models = {r["model"] for r in json.load(open(hf_hub_download(SPACE, "results.json", repo_type="space")))["rows"]}
    except Exception as ex:  # the page works without the link
        print(f"(could not read {SPACE} results.json: {ex})", file=sys.stderr)
        return
    for r in data["rows"]:
        if r["deepswe_model"] not in models:
            r["deepswe_model"] = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("board", choices=sorted(BOARDS))
    ap.add_argument("out")
    ap.add_argument("--no-jobs", action="store_true", help="don't list HF Jobs (every run counts as finished)")
    a = ap.parse_args()
    running = set() if a.no_jobs else running_jobs()
    data, changes = build(a.board, running)
    check_links(data)
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    p = a.board
    for r in data["rows"]:
        s = f"{r[p + '_score']:5.1f} [{r[p + '_ci_low']:4.1f}, {r[p + '_ci_high']:4.1f}]" if r[p + "_score"] is not None else f"  {r[p + '_status']}".ljust(19)
        extra = f"  att {r['tb41_attempts']} r1 {r['tb41_scored_r1']} r2 {r['tb41_scored_r2']}" if p == "tb41" and "tb41_attempts" in r else ""
        print(f"{s}  {r[p + '_scored']:2d}/{r[p + '_total']}{extra}  {r['model']}  <- {r['deepswe_model'] or '-'}")
    if changes:
        print(f"\n{len(changes)} scores differ from counting ungraded tasks as 0 (the rule until 2026-12-23):")
        for model, old, new, g in sorted(changes, key=lambda c: c[1] - c[2]):
            print(f"{old:5.1f} -> {new:5.1f}  {g.graded}/{len(g.ids)}  {model}  {g.infra or 'no finished trial'}")
