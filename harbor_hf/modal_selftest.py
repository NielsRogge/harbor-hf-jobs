"""Self-test of harbor_hf.modal_env on a real Modal sandbox (no model calls except one tiny one).

    python -m harbor_hf.modal_selftest <task_root> <task>      (MODE=modal-selftest in a Job)

Starts the task's agent environment with the codex preinstall and the model relay, then checks:
a short command and a heredoc through the detached-exec path, the network policy switch to
no-network (NET_CHECK), and GET /v1/models + one 5-token chat completion through the relay tunnel
while the sandbox has no network. Prints SELFTEST lines with timings.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(message)s", stream=sys.stdout)
for noisy in ("hpack", "grpclib", "urllib3", "httpx", "asyncio", "modal"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


async def step(name, coro, timeout=180):
    t0 = time.monotonic()
    print(f"SELFTEST {name} ...", flush=True)
    try:
        res = await asyncio.wait_for(coro, timeout)
        print(f"SELFTEST {name} ok {time.monotonic() - t0:.1f}s {str(res)[:600]!r}", flush=True)
        return True if res is None else res
    except BaseException as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"SELFTEST {name} FAILED {time.monotonic() - t0:.1f}s {type(e).__name__}: {str(e)[:600]}", flush=True)
        return None


async def main(root: Path, task_name: str) -> None:
    from harbor.models.task.config import NetworkPolicy
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths

    from harbor_hf.modal_env import ModalEnvironment

    model = os.environ.get("SELFTEST_MODEL", "Amazon-FMR/Ergo:relace")
    os.environ.setdefault("HF_JOBS_AGENT_PREINSTALL", "codex@0.162.1")
    os.environ.setdefault("HF_JOBS_MODEL_RELAY", f"router.huggingface.co|{model}|{os.environ.get('HF_BILL_TO', '')}")
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    task = Task(root / task_name)
    tp = TrialPaths(Path(tempfile.mkdtemp()) / "trial")
    tp.mkdir() if hasattr(tp, "mkdir") else None
    env = ModalEnvironment(
        task.paths.environment_dir, environment_name=task_name, session_id=f"selftest-{os.urandom(3).hex()}",
        trial_paths=tp, task_env_config=task.config.environment, app_name="harbor-hf-jobs-selftest",
        network_policy=task.config.environment.resolve_baseline(),
        phase_network_policies=[NetworkPolicy(network_mode="no-network")],
        logger=logging.getLogger("env"))
    if await step("start", env.start(force_build=False), 1800) is None:
        return
    try:
        await step("exec-short-stream", env.exec("echo hi; id -un", timeout_sec=30))
        await step("exec-detached-short", env.exec("echo detached; sleep 2; echo done"), 120)
        await step("exec-detached-heredoc", env.exec("cat >/tmp/x.txt <<EOF\n{\n}\nEOF\ncat /tmp/x.txt"), 120)
        await step("exec-detached-trailing-heredoc", env.exec(
            "cat >/tmp/y.txt <<TOML\nk = 1\nTOML"), 120)
        await step("exec-detached-syntax-error", env.exec("echo (unclosed"), 120)
        await step("exec-long-command", env.exec(
            "cat >/tmp/big.txt <<'EOF'\n" + "x" * 100000 + "\nEOF\nwc -c /tmp/big.txt", timeout_sec=60))
        await step("set-no-network", env.set_network_policy(NetworkPolicy(network_mode="no-network")), 180)
        await step("exec-detached-after-switch", env.exec("echo still-here"), 120)
        await step("relay-models", env.exec("python3 -c \"import urllib.request;print(urllib.request.urlopen("
                                            "'http://127.0.0.1:18444/v1/models',timeout=60).read()[:200])\"",
                                            timeout_sec=90))
        body = '{"model":"x","max_tokens":5,"messages":[{"role":"user","content":"Say ok"}]}'
        await step("relay-chat", env.exec(
            "python3 -c \"import urllib.request,sys;r=urllib.request.Request('http://127.0.0.1:18444/v1/chat/completions',"
            f"data=sys.argv[1].encode(),headers={{'Content-Type':'application/json'}});"
            "print(urllib.request.urlopen(r,timeout=120).read()[:400])\" " + repr(body), timeout_sec=150), 180)
        await step("codex-version", env.exec("codex --version", timeout_sec=60))
    finally:
        await step("stop", env.stop(delete=True), 120)


if __name__ == "__main__":
    import atexit
    import faulthandler

    faulthandler.enable()
    atexit.register(lambda: print("SELFTEST process exiting", flush=True))
    try:
        asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
