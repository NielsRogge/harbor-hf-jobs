"""MLX rows (harbor_hf/models.yaml `engine: mlx`): serving settings, the traces-repo check and the speed probe.

The MLX path (docs/MLX.md) runs outside HF Jobs. Machines and who talks to whom:

    runner machine (e.g. a VPS on the tailnet; harbor_hf/mlx_run.py)
      - SSH over the tailnet to the Mac: starts/stops scripts/mlx/serve_mlx.sh, holds a port forward
        127.0.0.1:<local> -> Mac 127.0.0.1:<port> (mlx_lm.server listens on the Mac's loopback only)
      - runs the Harbor orchestrator (python -m harbor_hf.run) with HF Jobs sandboxes, billed to HF_BILL_TO
      - runs relay.py per trial on its loopback, upstream = the SSH forward (HF_JOBS_RELAY_SIDE=orchestrator)
      - opens a WebSocket into each agent sandbox through the sandbox's authenticated HF proxy (harbor_hf/ws_link.py)
      - uploads traces to a private OpenEvals/<benchmark>-harbor-traces dataset
    HF sandbox: Pi -> 127.0.0.1:18444 -> ws_link_server.py -> (the runner's WebSocket) -> relay.py -> Mac
    Mac: only sshd is used from outside; mlx_lm.server binds 127.0.0.1. Nothing is exposed to the internet.

Pure Python (no MLX, no network unless a function says so), so the tests run on Linux CI.
"""
from __future__ import annotations

import json
import shlex
import statistics
from dataclasses import dataclass, field

from harbor_hf import models

# Pins (2026-12-31). mlx-lm 0.32.2 is the latest release (2026-10-16); mlx 0.32.5 (2026-11-25) satisfies it and the
# mlx >= 0.32.3 of mlx-lm main / ml-explore/mlx-lm#2141 (the Qwen4 row's MLX_LM_SPEC).
MLX_VERSION = "0.32.5"
MLX_LM_SPEC = "mlx-lm==0.32.2"
HUB_VERSION = "2.4.0"  # huggingface_hub on the Mac, for `hf download` (the same as pyproject.toml)
# oMLX (MLX_ENGINE omlx), for the checkpoints mlx-lm cannot load (Jundot's oQh). The release wheel ships the Metal kernels.
OMLX_WHEEL = ("https://github.com/jundot/omlx/releases/download/v0.8.9/"
              "omlx-0.8.9-cp312-cp312-macosx_15_0_universal2.whl")  # 2026-12-23, the latest stable release
OMLX_WHEEL_SHA256 = "2483ead24e549df4f30262b856c5433b15f6e4a0330f8b024879a1f47aac410d"
ENGINES = ("mlx_lm", "omlx")
# mlx_lm.server's sampling flags (MLX_SAMPLING) -> oMLX's per-model settings.
OMLX_SAMPLING = {"--temp": "temperature", "--top-p": "top_p", "--top-k": "top_k", "--min-p": "min_p"}
DEFAULT_PORT = 18080
# What our llama.cpp / vLLM serving passes to every template (harbor_hf/reasoning_history.PRESERVE_KWARGS).
PRESERVE_KWARGS = {"preserve_thinking": True, "preserve_reasoning": True, "clear_thinking": False,
                   "drop_thinking": False, "truncate_history_thinking": False}
# New engines get a probe first (.claude/skills/verify/RULES.md): >= ~20 tok/s per request with 4 in flight.
PROBE_MIN_TOK_S_AT_4 = 20.0
# The 8 TB 2.1 tasks of every GPU probe (scripts/queue_suites.py SABI_PROBE_TASKS).
PROBE_TASKS = ("fix-git", "regex-log", "log-summary-date-ranges", "openssl-selfsigned-cert", "prove-plus-comm",
               "sqlite-with-gcov", "cancel-async-tasks", "git-multibranch")
# The microbenchmark of the GPU probes (LLAMA_PREBENCH_ARGS): 1 and 4 requests, 16k and 64k-token prompts, 256 tokens.
BENCH_CONCURRENCY = (1, 4)
BENCH_CONTEXTS = (16000, 64000)
BENCH_N_PREDICT = 256
# Benchmarks the runner knows: profile name and the env of their Pi suite in scripts/queue_suites.py.
SUITES = {
    "tb21": {"BENCHMARK": "terminal-bench-2-1", "TIMEOUT_MULTIPLIER": "2.5", "N_ATTEMPTS": "1",
             "TRACES_REPO": "OpenEvals/terminal-bench-harbor-traces"},
    "deepswe": {"BENCHMARK": "deep-swe", "TIMEOUT_MULTIPLIER": "2.5", "N_ATTEMPTS": "1",
                "TRACES_REPO": "OpenEvals/deep-swe-harbor-traces"},
    # AutomationBench (the index's 300 tasks) has no sandboxes and no Harbor: evals/api/local.py runs Pi on the runner
    # machine, as the GPU jobs do on theirs (queue_suites ab-pi-*: same subset, step cap and output cap).
    "ab": {"BENCHMARK": "automationbench", "TRACES_REPO": "OpenEvals/automationbench-local-results"},
}


def rows() -> dict[str, dict]:
    """The engine: mlx rows of models.yaml."""
    return {k: v for k, v in models.load().items() if v.get("engine") == "mlx"}


@dataclass
class ServeConfig:
    """How scripts/mlx/serve_mlx.sh serves one row (all of it goes to the Mac as environment variables)."""
    key: str
    model: str
    revision: str
    mlx_lm_spec: str = MLX_LM_SPEC
    mlx_version: str = MLX_VERSION
    sampling: str = ""
    effort: str = ""
    port: int = DEFAULT_PORT
    max_tokens: int = 32768
    decode_concurrency: int = 4
    prompt_concurrency: int = 4
    prompt_cache_size: int = 8
    prompt_cache_bytes: str = "32GB"
    extra_args: str = ""
    template_kwargs: dict = field(default_factory=dict)
    engine: str = "mlx_lm"
    context: int = 262144  # omlx only: mlx_lm.server has no limit of its own
    omlx_wheel: str = OMLX_WHEEL
    omlx_wheel_sha256: str = OMLX_WHEEL_SHA256
    omlx_settings: dict = field(default_factory=dict)

    @property
    def server(self) -> str:
        """The serving software, for logs and the probe JSON."""
        return self.omlx_wheel.rsplit("/", 1)[-1] if self.engine == "omlx" else self.mlx_lm_spec

    def model_settings(self) -> dict:
        """oMLX's settings of the model: what mlx_lm.server gets as flags, plus the checkpoint's own MTP head."""
        flags = shlex.split(self.sampling)
        sampling = {OMLX_SAMPLING[k]: float(v) if k != "--top-k" else int(v) for k, v in zip(flags[::2], flags[1::2])}
        return {"model_alias": self.model, "is_default": True, "is_pinned": True, "max_context_window": self.context,
                "max_tokens": self.max_tokens, "presence_penalty": 0.0, "repetition_penalty": 1.0, **sampling,
                "chat_template_kwargs": self.chat_template_args(), **self.omlx_settings}

    def chat_template_args(self) -> dict:
        args = dict(PRESERVE_KWARGS)
        if self.effort and self.effort != "default":
            args["reasoning_effort"] = self.effort
        args.update(self.template_kwargs)
        return args

    def server_args(self) -> list[str]:
        """The server's flags after --model/--host/--port (which serve_mlx.sh adds)."""
        if self.engine == "omlx":
            return ["--max-concurrent-requests", str(self.decode_concurrency), "--memory-guard", "safe",
                    "--hot-cache-max-size", self.prompt_cache_bytes, *shlex.split(self.extra_args)]
        out = shlex.split(self.sampling)
        out += ["--max-tokens", str(self.max_tokens),
                "--decode-concurrency", str(self.decode_concurrency),
                "--prompt-concurrency", str(self.prompt_concurrency),
                "--prompt-cache-size", str(self.prompt_cache_size),
                "--prompt-cache-bytes", self.prompt_cache_bytes,
                "--chat-template-args", json.dumps(self.chat_template_args(), separators=(",", ":"))]
        return out + shlex.split(self.extra_args)

    def remote_env(self) -> dict[str, str]:
        """Environment for serve_mlx.sh on the Mac (no secrets: the model repos are public)."""
        out = {"MLX_ROW": self.key, "MLX_MODEL": self.model, "MLX_REVISION": self.revision,
               "MLX_LM_SPEC": self.mlx_lm_spec, "MLX_VERSION": self.mlx_version, "MLX_PORT": str(self.port),
               "MLX_SERVER_ARGS": shlex.join(self.server_args())}
        if self.engine == "omlx":
            out.update({"MLX_ENGINE": "omlx", "OMLX_WHEEL": self.omlx_wheel, "OMLX_WHEEL_SHA256": self.omlx_wheel_sha256,
                        "OMLX_MODEL_SETTINGS": json.dumps(self.model_settings(), separators=(",", ":"))})
        return out


def serve_config(key: str, env: dict | None = None) -> ServeConfig:
    """A row's ServeConfig; MLX_* variables in `env` (the runner's environment) override the row."""
    m = rows()
    if key not in m:
        raise SystemExit(f"{key}: not an engine: mlx row of harbor_hf/models.yaml (have: {', '.join(sorted(m))})")
    row = m[key]["env"]
    env = env or {}

    def get(name, default=""):
        return env.get(name) or row.get(name) or default

    if len(get("MLX_REVISION")) != 40:
        raise SystemExit(f"{key}: MLX_REVISION must be a full commit sha (got {get('MLX_REVISION')!r})")
    engine = get("MLX_ENGINE", "mlx_lm")
    if engine not in ENGINES:
        raise SystemExit(f"{key}: MLX_ENGINE {engine!r} (have: {', '.join(ENGINES)})")
    slots = int(get("N_CONCURRENT", "4"))
    return ServeConfig(
        key=key, model=get("MLX_MODEL"), revision=get("MLX_REVISION"),
        mlx_lm_spec=get("MLX_LM_SPEC", MLX_LM_SPEC), mlx_version=get("MLX_VERSION", MLX_VERSION),
        sampling=get("MLX_SAMPLING"), effort=get("REASONING_EFFORT"), port=int(get("MLX_PORT", str(DEFAULT_PORT))),
        max_tokens=int(get("MLX_MAX_TOKENS", "32768")), decode_concurrency=int(get("MLX_DECODE_CONCURRENCY", str(slots))),
        prompt_concurrency=int(get("MLX_PROMPT_CONCURRENCY", str(slots))),
        prompt_cache_size=int(get("MLX_PROMPT_CACHE_SIZE", str(2 * slots))),
        prompt_cache_bytes=get("MLX_PROMPT_CACHE_BYTES", "32GB"), extra_args=get("MLX_ARGS"),
        template_kwargs=json.loads(get("MLX_TEMPLATE_KWARGS", "{}")), engine=engine,
        omlx_wheel=get("OMLX_WHEEL", OMLX_WHEEL), omlx_wheel_sha256=get("OMLX_WHEEL_SHA256", OMLX_WHEEL_SHA256),
        omlx_settings=json.loads(get("OMLX_SETTINGS", "{}")))


def run_env(key: str, suite: str, local_port: int, env: dict | None = None) -> dict[str, str]:
    """Environment for python -m harbor_hf.run on the runner machine (added to its own environment)."""
    cfg = serve_config(key, env)
    row = rows()[key]["env"]
    env = env or {}
    if suite not in SUITES:
        raise SystemExit(f"unknown suite {suite!r} (have: {', '.join(SUITES)})")
    out = dict(SUITES[suite])
    out.update({
        "AGENT": "pi", "MODEL_ID": cfg.model, "PROVIDER": "mlx",
        "MODEL_BASE_URL": f"http://127.0.0.1:{local_port}/v1",
        "MODEL_RELAY_UPSTREAM": f"http://127.0.0.1:{local_port}",
        "HF_JOBS_RELAY_SIDE": "orchestrator", "HF_RELAY_MLX": "1",
        "HF_BILL_TO": "huggingface", "HF_JOBS_NAMESPACE": "huggingface",
        "N_CONCURRENT": row.get("N_CONCURRENT", "4"),
        "MODEL_API_KEY": "none",
    })
    for k in ("REASONING_EFFORT", "REASONING_HISTORY"):
        if row.get(k):
            out[k] = row[k]
    # mlx_lm.server has no prompt-rendering endpoint, so harbor_hf.run's preflights only log "not checked" for it: the
    # template is checked offline before the run instead (scripts/check_template.py --row, harbor_hf/mlx_run.py).
    for k in ("TRACES_REPO", "TIMEOUT_MULTIPLIER", "N_ATTEMPTS", "PI_CONTEXT_WINDOW"):
        if env.get(k):
            out[k] = env[k]
    if suite == "ab":  # what was served, for the run's summary.json
        out.update({"MLX_MODEL": cfg.model, "MLX_REVISION": cfg.revision, "MLX_SERVER": cfg.server})
    return out


# ------------------------------------------------------------------------------------------ traces repo

def check_traces_repo(repo: str, api=None) -> str:
    """Refuse anything but a private OpenEvals/ dataset (a missing one is fine: harbor_hf.upload creates it private)."""
    if not repo or not repo.startswith("OpenEvals/") or repo.count("/") != 1:
        raise SystemExit(f"TRACES_REPO must be OpenEvals/<name> (got {repo!r})")
    if api is None:
        return "unchecked"
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        info = api.repo_info(repo, repo_type="dataset", expand=["private"])
    except RepositoryNotFoundError:
        return "missing (will be created private)"
    if info.private is not True:
        raise SystemExit(f"{repo} is not private: refusing to run (traces hold benchmark task files)")
    return "private"


def missing_permissions(whoami: dict, jobs_ns: str = "huggingface", traces_org: str = "OpenEvals") -> list[str]:
    """What a fine-grained token lacks for a run: job.write on the billed namespace, repo write on the traces org.
    Other token kinds list no scopes: nothing to say about them. A dataset the token cannot see answers 404, which
    check_traces_repo reads as "missing", so this check comes first."""
    tok = (whoami.get("auth") or {}).get("accessToken") or {}
    if tok.get("role") != "fineGrained":
        return []
    have: dict[str, set] = {}
    for s in (tok.get("fineGrained") or {}).get("scoped") or []:
        have.setdefault((s.get("entity") or {}).get("name"), set()).update(s.get("permissions") or [])
    return [f"{perm} on {ns}" for ns, perm in ((jobs_ns, "job.write"), (traces_org, "repo.write"))
            if perm not in have.get(ns, set())]


# ------------------------------------------------------------------------------------------ speed probe

def bench_record(prompt_tokens: int | None, completion_tokens: int | None, t_start: float, t_first: float | None,
                 t_end: float) -> dict:
    """One request's timings: prefill tok/s (prompt tokens / time to first token) and decode tok/s (after the first
    token), reported separately as for the GPU probes."""
    ttft = (t_first or t_end) - t_start
    decode_s = t_end - t_first if t_first else 0.0
    rec = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "ttft_s": round(ttft, 3),
           "prefill_tok_s": round(prompt_tokens / ttft, 1) if prompt_tokens and ttft > 0 else None,
           "decode_tok_s": round((completion_tokens - 1) / decode_s, 2)
           if completion_tokens and completion_tokens > 1 and decode_s > 0 else None}
    return rec


def bench_summary(context: int, concurrency: int, records: list[dict], wall_s: float) -> dict:
    def mean(k):
        v = [r[k] for r in records if r.get(k) is not None]
        return round(statistics.mean(v), 2) if v else None

    total = sum(r.get("completion_tokens") or 0 for r in records)
    return {"context": context, "concurrency": concurrency, "wall_s": round(wall_s, 1),
            "ttft_s_mean": mean("ttft_s"), "prefill_tok_s_per_request": mean("prefill_tok_s"),
            "decode_tok_s_per_request": mean("decode_tok_s"),
            "decode_tok_s_aggregate": round(total / wall_s, 1) if wall_s > 0 else None,
            "completion_tokens": [r.get("completion_tokens") for r in records],
            "errors": sum(1 for r in records if r.get("error"))}


def tb_summary(results: dict | None) -> dict | None:
    """The 8-task run's results/<job>.json (harbor_hf.live.summarize) reduced to the probe's fields."""
    if not results:
        return None
    errs = [e for t in results.get("tasks", {}).values() for e in t.get("errors", [])]
    msgs = " ".join((e.get("message") or "") + " " + (e.get("error") or "") for e in errs)
    return {"job": results.get("job"), "n_finished": results.get("n_finished"), "n_scored": results.get("n_scored"),
            "n_errored": results.get("n_errored"), "mean_reward": results.get("mean_reward"),
            "solved": sorted(k for k, t in results.get("tasks", {}).items() if (t.get("mean") or 0) >= 1),
            "model_server_errors": msgs.count("ModelServerError")}


def probe_report(key: str, bench: list[dict], tb: dict | None = None, machine: dict | None = None,
                 server: dict | None = None) -> dict:
    """The probe JSON: comparable to the GPU probes (BENCH lines of scripts/bench_openai.py, 8 TB 2.1 tasks)."""
    at4 = [b["decode_tok_s_per_request"] for b in bench if b["concurrency"] == 4 and b.get("decode_tok_s_per_request")]
    at4_min = min(at4) if at4 else None
    checks = {"decode_tok_s_per_request_at_4_min": at4_min,
              "speed_ok": at4_min is not None and at4_min >= PROBE_MIN_TOK_S_AT_4,
              "bench_errors": sum(b.get("errors", 0) for b in bench)}
    if tb is not None:
        checks["tb_all_scored"] = tb.get("n_scored") == len(PROBE_TASKS) and not tb.get("n_errored")
    return {"row": key, "engine": "mlx", "machine": machine or {}, "server": server or {}, "bench": bench,
            "tb21_8": tb, "checks": checks, "threshold_tok_s_at_4": PROBE_MIN_TOK_S_AT_4}


def human_summary(report: dict) -> str:
    lines = [f"MLX probe: {report['row']} ({report.get('server', {}).get('model', '?')})"]
    if report.get("machine"):
        lines.append("machine: " + ", ".join(f"{k}={v}" for k, v in report["machine"].items()))
    lines.append(f"{'ctx':>7} {'conc':>4} {'ttft s':>7} {'prefill tok/s':>14} {'decode tok/s/req':>17} {'aggr tok/s':>11}")
    for b in report["bench"]:
        lines.append(f"{b['context']:>7} {b['concurrency']:>4} {b['ttft_s_mean'] or '-':>7} "
                     f"{b['prefill_tok_s_per_request'] or '-':>14} {b['decode_tok_s_per_request'] or '-':>17} "
                     f"{b['decode_tok_s_aggregate'] or '-':>11}")
    c = report["checks"]
    lines.append(f"decode at 4 in flight (min over contexts): {c['decode_tok_s_per_request_at_4_min']} tok/s per request "
                 f"-> {'PASS' if c['speed_ok'] else 'BELOW'} the >= {report['threshold_tok_s_at_4']:.0f} tok/s rule")
    tb = report.get("tb21_8")
    if tb:
        lines.append(f"TB 2.1 (8 tasks, Pi, 4 in flight): {tb['n_scored']}/{len(PROBE_TASKS)} scored, mean reward "
                     f"{tb['mean_reward']}, {tb['n_errored']} errored, {tb['model_server_errors']} model-server errors "
                     f"(job {tb['job']})")
    return "\n".join(lines)


def extrapolate_hours(probe_wall_hours: float, probe_tasks: int, suite_tasks: int, attempts: int = 1) -> float:
    """Rough wall hours of a full run at the probe's pace and concurrency: the probe's wall time per task times the
    suite's task count (the 8 probe tasks are mostly short ones, so treat it as a lower bound)."""
    return round(probe_wall_hours / max(probe_tasks, 1) * suite_tasks * attempts, 1)
