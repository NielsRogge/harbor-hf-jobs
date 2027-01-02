"""Run an MLX row (harbor_hf/models.yaml `engine: mlx`) from a machine on the Mac's tailnet, e.g. a VPS. docs/MLX.md.

    python -m harbor_hf.mlx_run probe  --row mlx-qwen4-4bit [--bench-only]
    python -m harbor_hf.mlx_run run    --row mlx-qwen4-4bit --suite tb21 [--tasks a,b] [--resume] [--keep-server]
    python -m harbor_hf.mlx_run run    --row mlx-qwen4-oq4h --suite ab [--limit N] [--resume]   # AutomationBench
    python -m harbor_hf.mlx_run status [--row KEY]
    python -m harbor_hf.mlx_run stop   [--row KEY]

(scripts/mlx/run_mlx_eval.sh and scripts/mlx/speed_probe.sh wrap these.)

Machines: this one SSHes to the Mac (MLX_SSH=user@host, from the environment only; key auth, BatchMode), copies
scripts/mlx/serve_mlx.sh there, starts or attaches mlx_lm.server on the Mac's 127.0.0.1, and holds an SSH port forward
127.0.0.1:MLX_LOCAL_PORT -> Mac 127.0.0.1:<port>. The Harbor orchestrator runs here, with sandboxes on HF Jobs
(HF_BILL_TO=HF_JOBS_NAMESPACE=huggingface); each trial's model relay runs here too and reaches the sandbox over a
WebSocket this machine opens through the sandbox's authenticated proxy (HF_JOBS_RELAY_SIDE=orchestrator). Traces go to the
benchmark's private OpenEvals/... dataset. On exit (normal, error, Ctrl-C or SIGTERM) the run's leftover sandboxes are
cancelled, the forward closed and the server stopped (--keep-server keeps it for a next run; its idle watchdog stops it
after MLX_IDLE_MINUTES anyway).

Code: the run uses this checkout as it is; GIT_REF (optional) must equal HEAD, and tracked files must be clean.
Resume: runs are recorded in MLX_STATE_DIR (default ~/.cache/harbor-mlx); --resume reruns only the tasks without a
reward in the earlier runs of the same row and suite (harbor_hf.run RESUME_FROM) with the same TASKS.

AutomationBench (--suite ab) uses no sandboxes: evals/api/local.py runs Pi here, with only the benchmark's own simulated
tools, through one relay.py on this machine's loopback. Its run continues in the same results folder; finished tasks are
kept in MLX_STATE_DIR (they hold benchmark data: never commit or publish them).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from harbor_hf import mlx

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVE_SCRIPT = REPO_ROOT / "scripts" / "mlx" / "serve_mlx.sh"
REMOTE_SCRIPT = "mlx-evals/serve_mlx.sh"  # relative to the remote home
PI_VERSION = "1.10.0"  # AutomationBench only, as evals/api/local.py (the sandboxes' Pi: harbor_hf/run.py)


def state_dir() -> Path:
    d = Path(os.environ.get("MLX_STATE_DIR") or Path.home() / ".cache" / "harbor-mlx")
    d.mkdir(parents=True, exist_ok=True)
    return d


def log(msg: str) -> None:
    print(f"[mlx_run {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------ SSH

def ssh_target() -> str:
    t = os.environ.get("MLX_SSH", "").strip()
    if not t:
        raise SystemExit("Set MLX_SSH=<user>@<mac host on the tailnet> (never commit it)")
    return t


def ssh_base() -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
            *shlex.split(os.environ.get("MLX_SSH_OPTS", "")), ssh_target()]


# serve_mlx.sh's own knobs: forwarded from this shell to the Mac when set.
FORWARDED = ("MLX_FORCE", "MLX_ALLOW_OTHERS", "MLX_REPLACE", "MLX_IDLE_MINUTES", "MLX_MAX_HOURS", "MLX_START_TIMEOUT",
             "MLX_KV_HEADROOM_GB", "MLX_MIN_FREE_DISK_GB")


def remote_command(sub: str, env: dict[str, str]) -> str:
    """The shell command run on the Mac (its login shell): env assignments + serve_mlx.sh <sub>."""
    env = {**{k: os.environ[k] for k in FORWARDED if os.environ.get(k)}, **env}
    assigns = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    home = os.environ.get("MLX_REMOTE_HOME")
    if home:
        assigns = f"MLX_HOME={shlex.quote(home)} " + assigns
    return f"{assigns} bash \"$HOME\"/{REMOTE_SCRIPT} {sub}".strip()


def ssh_serve(sub: str, env: dict[str, str] | None = None, check: bool = True) -> int:
    if sub == "start":  # always the checkout's script
        with open(SERVE_SCRIPT, "rb") as f:
            subprocess.run([*ssh_base(), f"mkdir -p \"$HOME\"/{Path(REMOTE_SCRIPT).parent} && "
                            f"cat > \"$HOME\"/{REMOTE_SCRIPT}"], stdin=f, check=True)
    r = subprocess.run([*ssh_base(), remote_command(sub, env or {})])
    if check and r.returncode:
        raise SystemExit(f"serve_mlx.sh {sub} failed on the Mac (exit {r.returncode})")
    return r.returncode


class Tunnel:
    """ssh -N -L 127.0.0.1:local -> Mac 127.0.0.1:remote."""

    def __init__(self, local: int, remote: int):
        self.local, self.remote, self.proc = local, remote, None

    def __enter__(self):
        self.proc = subprocess.Popen([*ssh_base()[:-1], "-N", "-o", "ExitOnForwardFailure=yes",
                                      "-L", f"127.0.0.1:{self.local}:127.0.0.1:{self.remote}", ssh_target()],
                                     stdin=subprocess.DEVNULL)
        for _ in range(60):
            if self.proc.poll() is not None:
                raise SystemExit(f"SSH port forward exited ({self.proc.returncode}); is 127.0.0.1:{self.local} free?")
            if health(self.local):
                log(f"port forward 127.0.0.1:{self.local} -> Mac 127.0.0.1:{self.remote} up, /health ok")
                return self
            time.sleep(1)
        raise SystemExit("mlx_lm.server did not answer /health through the port forward")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


# ------------------------------------------------------------------------------------------ checks

def check_code() -> str:
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"Uncommitted changes in {REPO_ROOT}: the run must use a commit (git stash, or commit)")
    want = os.environ.get("GIT_REF", "").strip()
    if want:
        full = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", f"{want}^{{commit}}"], capture_output=True,
                              text=True).stdout.strip()
        if full != head:
            raise SystemExit(f"GIT_REF={want} is not the checkout's HEAD ({head[:12]}): git checkout --detach {want}")
    return head


def check_token() -> None:
    """Before anything starts on the Mac: can this token launch the sandboxes and write the traces?"""
    lacks = mlx.missing_permissions(_api().whoami())
    if lacks:
        raise SystemExit("the HF token lacks: " + ", ".join(lacks) + " (docs/MLX.md, Prerequisites)")


def check_template(key: str) -> None:
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "check_template.py"), "--row", key])
    if r.returncode:
        msg = f"scripts/check_template.py --row {key} failed: the served template does not match the row"
        if os.environ.get("MLX_TEMPLATE_CHECK") == "warn":
            log("WARNING " + msg)
        else:
            raise SystemExit(msg + " (MLX_TEMPLATE_CHECK=warn runs anyway)")


def cancel_leftover_sandboxes(label: str) -> None:
    """Cancel this run's sandboxes still running (Harbor stops them itself unless it was killed)."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        left = [j for j in api.list_jobs(labels={"harbor-run": label[:63]}, namespace="huggingface")
                if str(getattr(j.status, "stage", j.status)).upper() in ("RUNNING", "PENDING", "QUEUED")]
        for j in left:
            api.cancel_job(job_id=j.id, namespace="huggingface")
        log(f"cancelled {len(left)} leftover sandbox(es) of {label}" if left else f"no leftover sandboxes of {label}")
    except Exception as e:  # noqa: BLE001
        log(f"WARNING could not check leftover sandboxes (label harbor-run={label}): {e}; "
            f"check with: hf jobs ps --namespace huggingface")


# ------------------------------------------------------------------------------------------ server session

class Session:
    """Server started (or attached) on the Mac + the port forward; both undone on exit unless keep_server."""

    def __init__(self, key: str, keep_server: bool = False):
        self.cfg = mlx.serve_config(key, dict(os.environ))
        self.local = int(os.environ.get("MLX_LOCAL_PORT", str(mlx.DEFAULT_PORT)))
        self.keep = keep_server
        self.tunnel = None

    def __enter__(self):
        log(f"starting {self.cfg.key} on the Mac: {self.cfg.model}@{self.cfg.revision[:8]} ({self.cfg.server})")
        try:
            ssh_serve("start", self.cfg.remote_env())
            self.tunnel = Tunnel(self.local, self.cfg.port).__enter__()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        if self.tunnel:
            self.tunnel.__exit__()
        if self.keep:
            log("--keep-server: mlx_lm.server keeps running (its idle watchdog stops it); stop: mlx_run stop")
        else:
            ssh_serve("stop", check=False)


# ------------------------------------------------------------------------------------------ microbenchmark

WORDS = ("the of and to in is that for it as with was on be by this are from or at an which have not function value "
         "return error file path list object string number test result server model token build module class import "
         "system process memory thread request response config option default").split()
ASK = "\n\nIgnore the text above. Write the numbers from 1 to 5000 in English words, one per line, and nothing else."


def _prompt(n_tokens: int, seed: int) -> str:
    rng = random.Random(seed)  # distinct per request: no shared prefix in the prompt cache
    return " ".join(rng.choice(WORDS) for _ in range(int(n_tokens * 0.95)))


def _one(port: int, model: str, text: str, n_predict: int, out: list, i: int) -> None:
    body = {"model": model, "messages": [{"role": "user", "content": text + ASK}], "max_tokens": n_predict,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, chunks, usage = time.time(), None, 0, None
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ch = json.loads(line[5:])
                usage = ch.get("usage") or usage
                d = ((ch.get("choices") or [{}])[0].get("delta")) or {}
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    chunks += 1
                    first = first or time.time()
        end = time.time()
        rec = mlx.bench_record((usage or {}).get("prompt_tokens"), (usage or {}).get("completion_tokens") or chunks,
                               t0, first, end)
    except Exception as e:  # noqa: BLE001
        rec = {"error": f"{type(e).__name__}: {e}"[:300]}
    out[i] = rec


def bench(port: int, model: str, contexts=mlx.BENCH_CONTEXTS, concurrency=mlx.BENCH_CONCURRENCY,
          n_predict: int = mlx.BENCH_N_PREDICT) -> list[dict]:
    """Per-request prefill and decode tok/s at each prompt length and number of requests in flight."""
    warm: list = [None]
    _one(port, model, "Say OK.", 8, warm, 0)  # load and compile before timing
    results, seed = [], 1000
    for ctx in contexts:
        for c in concurrency:
            recs: list = [None] * c
            threads = []
            for i in range(c):
                seed += 1
                threads.append(threading.Thread(target=_one, args=(port, model, _prompt(ctx, seed), n_predict, recs, i)))
            t0 = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            s = mlx.bench_summary(ctx, c, [r or {"error": "no result"} for r in recs], time.time() - t0)
            log("BENCH " + json.dumps(s))
            results.append(s)
    return results


# ------------------------------------------------------------------------------------------ harbor run

def job_name(suite: str, key: str, tag: str = "") -> str:
    from harbor_hf import benchmark

    prof = benchmark.load(mlx.SUITES[suite]["BENCHMARK"])
    prefix = prof.fmt(prof.traces.get("job_prefix", prof.name))
    return f"{prefix}-{key}{tag}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.urandom(3).hex()}"


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(proc: subprocess.Popen, grace: float = 120, term_grace: float = 15) -> None:
    """End harbor_hf.run and everything it started. A signal to harbor_hf.run alone leaves Harbor (its grandchild,
    through uvx) running, which goes on launching sandboxes. SIGINT first, so Harbor stops its sandboxes itself
    (grace 0: no SIGINT)."""
    pgid = proc.pid  # start_new_session: the leader of its own group
    steps = ((signal.SIGINT, grace), (signal.SIGTERM, term_grace), (signal.SIGKILL, 5))
    for sig, wait in steps if grace else steps[1:]:
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        end = time.time() + wait
        while time.time() < end:
            proc.poll()  # reap the leader, else it counts as alive
            if not group_alive(pgid):
                break
            time.sleep(0.2)
        if not group_alive(pgid):
            break
    proc.poll()


def run_harbor(key: str, suite: str, local_port: int, name: str, tasks: str | None, resume_from: list[str]) -> int:
    env = dict(os.environ)
    env.update(mlx.run_env(key, suite, local_port, env))
    repo = env["TRACES_REPO"]
    log(f"traces: {repo} ({mlx.check_traces_repo(repo, _api())})")
    env.update({"JOB_NAME": name, "HF_JOBS_RUN_LABEL": name, "GIT_REF": check_code(),
                "JOBS_DIR": str(REPO_ROOT / "jobs"), "PYTHONPATH": str(REPO_ROOT)})
    if tasks:
        env["TASKS"] = tasks
    if resume_from:
        env["RESUME_FROM"] = ",".join(resume_from)
    log(f"harbor_hf.run {suite} {key} job {name}" + (f" (resume from {len(resume_from)} run(s))" if resume_from else ""))
    proc = subprocess.Popen([sys.executable, "-m", "harbor_hf.run"], cwd=REPO_ROOT, env=env, start_new_session=True)
    stopping = threading.Event()

    def on_signal(sig, _frame):
        log(f"signal {sig}: stopping the run (Harbor stops its sandboxes)")
        stopping.set()

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        while proc.poll() is None and not stopping.is_set():
            time.sleep(0.5)
        if stopping.is_set():
            stop_group(proc)
            # --resume reads the uploaded results: one last sync, as the watcher died with the run.
            job_dir = REPO_ROOT / "jobs" / name
            if job_dir.exists():
                subprocess.run([sys.executable, "-m", "harbor_hf.live", "--job-dir", str(job_dir), "--repo", repo],
                               cwd=REPO_ROOT, env=env, timeout=300, check=False)
            return 130
        return proc.returncode
    finally:
        stop_group(proc, grace=30)
        for s, h in old.items():
            signal.signal(s, h)
        cancel_leftover_sandboxes(name)


# ------------------------------------------------------------------------------------------ AutomationBench

def ensure_pi(version: str) -> Path:
    """The folder of a private copy of Pi (the GPU jobs' version), installed in MLX_STATE_DIR on first use. local.py
    would otherwise install it system-wide, which is fine in a job's container but not on a shared machine."""
    prefix = state_dir() / f"pi-{version}"
    bin_dir = prefix / "node_modules" / ".bin"
    if not (bin_dir / "pi").exists():
        log(f"installing Pi {version} in {prefix}")
        prefix.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--prefix", str(prefix), "--no-fund", "--no-audit", "--ignore-scripts",
                        f"@earendil-works/pi-coding-agent@{version}"], check=True, stdout=subprocess.DEVNULL)
    return bin_dir


class Relay:
    """relay.py on this machine's loopback, in front of the SSH forward: one for the whole AutomationBench run. Pi needs
    it here as in the sandboxes: it passes the effort and the earlier reasoning on in the fields MLX servers read, and it
    keeps the HF token, which Pi sends as its API key, from reaching the Mac."""

    def __init__(self, upstream: str, model: str, stats: Path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.upstream, self.model, self.stats, self.proc = upstream, model, stats, None

    def __enter__(self):
        token = self.stats.with_suffix(".token")
        token.write_text("none")  # relay.py deletes it
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        self.proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "harbor_hf" / "relay.py"), str(self.port),
                                      self.upstream, self.model, "", str(token)], start_new_session=True,
                                     env={**env, "HF_RELAY_MLX": "1", "HF_RELAY_STATS": str(self.stats)})
        for _ in range(100):
            if self.proc.poll() is not None:
                break
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return self
            except OSError:
                time.sleep(0.1)
        self.__exit__()
        raise SystemExit("the model relay did not start")

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


def run_automationbench(key: str, local_port: int, name: str, limit: int | None) -> int:
    env = dict(os.environ)
    env.update(mlx.run_env(key, "ab", local_port, env))
    repo = env["TRACES_REPO"]
    log(f"results: {repo} ({mlx.check_traces_repo(repo, _api())})")
    # A folder per run: run.py reads back <domain>.json exports it finds there, which must not be another run's.
    work = state_dir() / "automationbench" / (name + (f"__limit{limit}" if limit else ""))
    work.mkdir(parents=True, exist_ok=True)
    for k in ("TASKS", "LIMIT"):
        env.pop(k, None)
    env.update({"JOB_NAME": name, "GIT_REF": check_code(), "PYTHONPATH": str(REPO_ROOT), "AB_WORKDIR": str(work),
                "AB_PI_CHECKPOINT": str(work / "tasks"),
                "PATH": f"{ensure_pi(env.get('PI_VERSION') or PI_VERSION)}{os.pathsep}{env['PATH']}"})
    if limit:
        env["LIMIT"] = str(limit)
    stopping = threading.Event()

    def on_signal(sig, _frame):
        log(f"signal {sig}: stopping AutomationBench (finished tasks are kept for --resume)")
        stopping.set()

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        with Relay(env["MODEL_RELAY_UPSTREAM"], env["MODEL_ID"], work / "relay-stats.json") as relay:
            env["MODEL_BASE_URL"] = f"http://127.0.0.1:{relay.port}/v1"
            done = len(list((work / "tasks").glob("*.json")))
            log(f"AutomationBench on {key}: {repo}/{work.name}" + (f" ({done} finished tasks kept)" if done else ""))
            proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "evals" / "api" / "local.py")], cwd=REPO_ROOT,
                                    env=env, start_new_session=True)
            try:
                while proc.poll() is None and not stopping.is_set():
                    time.sleep(0.5)
            finally:
                stop_group(proc, grace=0)  # SIGTERM at once: nothing to wait for, and no half-done task gets graded
            return 130 if stopping.is_set() else proc.returncode
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def record(key: str, suite: str) -> Path:
    return state_dir() / "runs" / f"{key}--{suite}.json"


def load_record(key: str, suite: str) -> dict:
    p = record(key, suite)
    return json.loads(p.read_text()) if p.exists() else {"jobs": [], "tasks": None}


def save_record(key: str, suite: str, rec: dict) -> None:
    p = record(key, suite)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))


def write_pid() -> Path:
    p = state_dir() / "runner.pid"
    if p.exists():
        try:
            other = int(p.read_text().split()[0])
            os.kill(other, 0)
            raise SystemExit(f"another mlx_run is running (pid {other}); mlx_run stop, or remove {p}")
        except (ProcessLookupError, ValueError):
            pass
    p.write_text(f"{os.getpid()}\n")
    return p


# ------------------------------------------------------------------------------------------ commands

def cmd_ab(a) -> int:
    """AutomationBench: one results folder per row, continued by --resume."""
    if a.tasks:
        raise SystemExit("AutomationBench runs its fixed subset: --limit N (tasks per domain) for a short test, not --tasks")
    suite = f"ab-limit{a.limit}" if a.limit else "ab"
    started = bool(load_record(a.row, suite)["jobs"])
    if a.resume and not started:
        raise SystemExit(f"nothing to resume: no earlier run of {a.row} {suite} in {record(a.row, suite)}")
    if started and not a.resume:
        raise SystemExit(f"{a.row} {suite} was started before: --resume continues it (or returns at once if it is done)")
    check_code()
    check_token()
    check_template(a.row)
    name = f"ab-pi-mac-{a.row}"
    pid = write_pid()
    try:
        with Session(a.row, a.keep_server) as s:
            save_record(a.row, suite, {"jobs": [name], "tasks": None})
            status = run_automationbench(a.row, s.local, name, a.limit)
    finally:
        pid.unlink(missing_ok=True)
    log(f"done: exit {status}" + ("" if status == 0 else "; continue with --resume"))
    return status


def cmd_run(a) -> int:
    if a.suite == "ab":
        return cmd_ab(a)
    if a.limit:
        raise SystemExit("--limit is for AutomationBench (ab); use --tasks")
    check_code()
    check_token()
    check_template(a.row)
    rec = load_record(a.row, a.suite)
    tasks = a.tasks or (rec.get("tasks") if a.resume else None)
    if a.resume and a.tasks and rec.get("tasks") and a.tasks != rec["tasks"]:
        raise SystemExit(f"--resume with other TASKS than the earlier runs ({rec['tasks']})")
    resume = rec["jobs"] if a.resume else []
    if a.resume and not resume:
        raise SystemExit(f"nothing to resume: no earlier run of {a.row} {a.suite} in {record(a.row, a.suite)}")
    name = job_name(a.suite, a.row)
    pid = write_pid()
    try:
        with Session(a.row, a.keep_server) as s:
            rec = {"jobs": [*resume, name] if a.resume else [name], "tasks": tasks}
            save_record(a.row, a.suite, rec)
            status = run_harbor(a.row, a.suite, s.local, name, tasks, resume)
    finally:
        pid.unlink(missing_ok=True)
    log(f"done: exit {status}; score: python -m harbor_hf.scoring --benchmark {mlx.SUITES[a.suite]['BENCHMARK']} "
        + " ".join(rec["jobs"]))
    return status


def machine_info() -> dict:
    r = subprocess.run([*ssh_base(), "sysctl -n machdep.cpu.brand_string hw.memsize hw.ncpu; sw_vers -productVersion"],
                       capture_output=True, text=True)
    parts = r.stdout.split("\n")
    try:
        return {"chip": parts[0].strip(), "memory_gb": round(int(parts[1]) / 1e9), "cpus": int(parts[2]),
                "macos": parts[3].strip()}
    except (IndexError, ValueError):
        return {}


def cmd_probe(a) -> int:
    check_code()
    if not a.bench_only:
        check_token()
        check_template(a.row)
    out_dir = Path(os.environ.get("MLX_RESULTS_DIR") or state_dir() / "probes")
    out_dir.mkdir(parents=True, exist_ok=True)
    pid = write_pid()
    tb = None
    try:
        with Session(a.row, a.keep_server) as s:
            cfg = s.cfg
            server = {"engine": cfg.engine, "software": cfg.server, "model": cfg.model, "revision": cfg.revision,
                      "args": cfg.server_args()}
            if cfg.engine == "omlx":
                server["model_settings"] = cfg.model_settings()
            else:
                server.update({"mlx_lm": cfg.mlx_lm_spec, "mlx": cfg.mlx_version})
            machine = machine_info()
            results = bench(s.local, cfg.model)
            if not a.bench_only:
                name = job_name("tb21", a.row, "-probe")
                t0 = time.time()
                run_harbor(a.row, "tb21", s.local, name, ",".join(mlx.PROBE_TASKS), [])
                wall_h = (time.time() - t0) / 3600
                from harbor_hf.live import summarize

                job_dir = REPO_ROOT / "jobs" / name
                tb = mlx.tb_summary(summarize(job_dir)) if job_dir.exists() else None
                if tb:
                    tb["wall_hours"] = round(wall_h, 2)
                    tb["full_tb21_hours_estimate"] = mlx.extrapolate_hours(wall_h, len(mlx.PROBE_TASKS), 89)
    finally:
        pid.unlink(missing_ok=True)
    report = mlx.probe_report(a.row, results, tb, machine, server)
    path = out_dir / f"probe-{a.row}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    print(mlx.human_summary(report))
    print(f"JSON: {path}")
    return 0 if report["checks"]["speed_ok"] else 3


def cmd_status(a) -> int:
    p = state_dir() / "runner.pid"
    print(f"local runner: {'pid ' + p.read_text().strip() if p.exists() else 'none'}")
    for f in sorted((state_dir() / "runs").glob("*.json")):
        print(f"recorded runs {f.stem}: {json.loads(f.read_text())['jobs']}")
    return ssh_serve("status", check=False)


def cmd_stop(a) -> int:
    p = state_dir() / "runner.pid"
    if p.exists():
        pid = int(p.read_text().split()[0])
        try:
            os.kill(pid, signal.SIGTERM)  # the runner stops Harbor, cancels sandboxes, closes the forward
            log(f"sent SIGTERM to runner {pid}; it stops the run and the server")
            for _ in range(480):  # Harbor's own shutdown, the last results sync, the server
                time.sleep(1)
                os.kill(pid, 0)
        except ProcessLookupError:
            pass
    return ssh_serve("stop", check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--row", required=True)
    r.add_argument("--suite", default="tb21", choices=sorted(mlx.SUITES))
    r.add_argument("--tasks", help="comma list (default: the profile's, all tasks)")
    r.add_argument("--limit", type=int, help="ab only: this many tasks per domain (a short test, in its own folder)")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--keep-server", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--row", required=True)
    p.add_argument("--bench-only", action="store_true", help="the raw microbenchmark only: no sandboxes")
    p.add_argument("--keep-server", action="store_true")
    for n in ("status", "stop"):
        sub.add_parser(n).add_argument("--row")
    a = ap.parse_args(argv)

    def interrupt(sig, _frame):  # SIGTERM / SIGHUP (e.g. the SSH session to this machine closed) clean up like Ctrl-C
        raise KeyboardInterrupt(f"signal {sig}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    return {"run": cmd_run, "probe": cmd_probe, "status": cmd_status, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
