"""Check the HF Jobs backend's network enforcement in real sandboxes.

    python -m harbor_hf.selftest [--allow-host api.anthropic.com]

Starts two sandboxes from a minimal python:3.12-slim Dockerfile: one in no-network
mode and one in allowlist mode, and checks what confined commands can reach.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import tempfile
from pathlib import Path

from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths

from harbor_hf.hf_jobs import HFJobsEnvironment

PY_HTTPS = (
    "python3 -c \"import urllib.request,urllib.error,sys\n"
    "try:\n urllib.request.urlopen('{url}',timeout=15); print('HTTP 200')\n"
    "except urllib.error.HTTPError as e: print('HTTP',e.code)\n"
    "except Exception as e: print('BLOCKED',type(e).__name__,e); sys.exit(3)\""
)
DIRECT = ("python3 -c \"import socket;socket.create_connection(('pypi.org',443),timeout=8);"
          "print('CONNECTED')\"")
LOOPBACK = ("(python3 -m http.server 8765 --bind 127.0.0.1 >/dev/null 2>&1 &) ; sleep 1; "
            "python3 -c \"import urllib.request;print('LOOPBACK',urllib.request.urlopen("
            "'http://127.0.0.1:8765',timeout=5).status)\"")


async def check(env: HFJobsEnvironment, name: str, cmd: str, want_ok: bool, results: list):
    r = await env.exec(cmd, timeout_sec=60)
    out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    ok = (r.return_code == 0) == want_ok
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: exit={r.return_code} {out[-1] if out else ''}",
          flush=True)


async def run(allow_host: str) -> bool:
    results: list[bool] = []
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Path(tmp) / "env"
        ctx.mkdir()
        (ctx / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /work\n")
        for mode, policy in [
            ("no-network", NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)),
            ("allowlist", NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                                        allowed_hosts=[allow_host])),
        ]:
            print(f"--- {mode}", flush=True)
            env = HFJobsEnvironment(
                environment_dir=ctx, environment_name="selftest", session_id=f"selftest-{mode}",
                trial_paths=TrialPaths(trial_dir=Path(tmp) / mode),
                task_env_config=EnvironmentConfig(cpus=2, memory_mb=4096),
                logger=logging.getLogger("selftest"), network_policy=policy,
            )
            try:
                await env.start(force_build=False)
                await check(env, "direct TCP to pypi.org:443", DIRECT, False, results)
                if mode == "allowlist":
                    await check(env, f"https://{allow_host} via proxy",
                                PY_HTTPS.format(url=f"https://{allow_host}/"), True, results)
                    await check(env, "https://pypi.org via proxy",
                                PY_HTTPS.format(url="https://pypi.org/"), False, results)
                    await check(env, "loopback relay port 8765", LOOPBACK, True, results)
                else:
                    await check(env, "https://pypi.org",
                                PY_HTTPS.format(url="https://pypi.org/"), False, results)
            finally:
                await env.stop(delete=True)
    print(f"{sum(results)}/{len(results)} checks passed", flush=True)
    return all(results)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-host", default="api.anthropic.com")
    args = ap.parse_args()
    raise SystemExit(0 if asyncio.run(run(args.allow_host)) else 1)


if __name__ == "__main__":
    main()
