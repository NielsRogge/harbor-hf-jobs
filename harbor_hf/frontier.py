"""Frontier API rows (models.yaml api-opus56, api-gpt63astra): Anthropic's and OpenAI's own APIs, run with Pi on CPU jobs.

User, 2027-01-02 ~14:35 UTC: benchmark Claude Opus 5.6 and GPT-6.3-Astra on DeepSWE, TB 2.1 and AutomationBench, hidden on
the boards by default (docs/LEADERBOARD_RULES.md). Nothing here runs on its own: the suites are off
(scripts/queue_suites.py FRONTIER_API) and are launched by hand (scripts/frontier_api.py) with a spend cap.

- PROVIDER=anthropic / openai selects the provider's own host, fixed here: api.anthropic.com and api.openai.com. No base URL
  is read from the environment (ANTHROPIC_BASE_URL, OPENAI_BASE_URL and the like are ignored).
- Keys: EVAL_ANTHROPIC_API_KEY / EVAL_OPENAI_API_KEY, named so that they never collide with a Claude Code or OpenAI SDK key
  of the launching shell. ANTHROPIC_API_KEY / OPENAI_API_KEY are read only as a fallback when the EVAL_ name is unset
  (warned: in a shell that runs Claude Code, ANTHROPIC_API_KEY may be Claude Code's own key). scripts/launch_job.sh passes
  the key to the job as a per-job secret under the EVAL_ name, as it does JUDGE_API_KEY.
- The key reaches only harbor_hf/relay.py (a token file it deletes; non-dumpable process), never a sandbox: the relay runs on
  the orchestrator (HF_JOBS_RELAY_SIDE=orchestrator, forced) and the sandbox's Pi reaches it through the relay link. Pi gets a
  dummy key.
- Spend: every relay of a run shares one ledger (HF_RELAY_SPEND_FILE) and refuses a call that could take the run past
  MAX_USD (HF_RELAY_MAX_USD), pricing each call from its own usage (relay.PRICES). MAX_USD is required, per job.
- Pi speaks the provider's API natively (harbor_hf/pi_config.py: anthropic-messages / openai-responses at pi@1.10.0).
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROVIDERS = {
    "anthropic": {"host": "api.anthropic.com", "api": "anthropic-messages", "key": "EVAL_ANTHROPIC_API_KEY",
                  "fallback": "ANTHROPIC_API_KEY"},
    "openai": {"host": "api.openai.com", "api": "openai-responses", "key": "EVAL_OPENAI_API_KEY",
               "fallback": "OPENAI_API_KEY"},
}
HOSTS = {p["host"]: name for name, p in PROVIDERS.items()}
# Pi's per-call output cap for these rows unless PI_MAX_TOKENS says otherwise (rows never set it; suites may): Opus 5.6's
# maximum, 128k, and at effort max its compaction summaries need 64k. The same for GPT-6.3-Astra.
MAX_OUTPUT = {"anthropic": 128000, "openai": 128000}
# Dummy keys other code puts in the environment for agents (harbor_hf/run.py, evals/api/ab_pi.py): never a real key.
DUMMY_KEYS = {"", "hf-jobs-relay", "none", "dummy"}


def is_frontier(provider: str | None) -> bool:
    return (provider or "") in PROVIDERS


def provider_of_host(host: str) -> str | None:
    return HOSTS.get(host)


def api_key(provider: str, env=None) -> tuple[str, str]:
    """(key, variable it came from): EVAL_<PROVIDER>_API_KEY, else the provider's usual variable as a fallback."""
    env = os.environ if env is None else env
    p = PROVIDERS[provider]
    for var in (p["key"], p["fallback"]):
        v = (env.get(var) or "").strip()
        if v not in DUMMY_KEYS:
            if var == p["fallback"]:
                print(f"frontier: {p['key']} is unset, using {var} (fallback)", file=sys.stderr)
            return v, var
    raise RuntimeError(f"{provider}: set {p['key']} (or {p['fallback']} as a fallback) to the evaluation key")


def relay_env(provider: str, effort: str, max_usd, spend_file) -> dict[str, str]:
    """The relay's environment for a frontier run (harbor_hf/relay.py HF_RELAY_*)."""
    if not effort:
        raise ValueError("frontier rows need REASONING_EFFORT (Opus 5.6's default is medium, GPT's the provider's)")
    usd = float(max_usd or 0)
    if not usd > 0:
        raise ValueError("frontier rows need MAX_USD (> 0), the run's hard spend cap")
    return {"HF_RELAY_API": PROVIDERS[provider]["api"], "HF_RELAY_EFFORT": effort, "HF_RELAY_MAX_USD": repr(usd),
            "HF_RELAY_SPEND_FILE": str(spend_file)}


def preflight(provider: str, model: str, timeout: float = 30) -> None:
    """A free check before any sandbox starts: the key is accepted and the model exists (GET /v1/models/<id>: no tokens)."""
    key, _ = api_key(provider)
    host = PROVIDERS[provider]["host"]
    if provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": f"Bearer {key}"}
    req = urllib.request.Request(f"https://{host}/v1/models/{model}", headers=headers)
    try:
        body = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{provider} preflight for {model}: HTTP {e.code} {e.reason}") from None
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{provider} preflight for {model}: {type(e).__name__}: {str(e)[:200]}") from None
    if body.get("id") != model:
        raise SystemExit(f"{provider} preflight: asked for {model}, got {str(body)[:200]}")


def spend(spend_file) -> dict:
    try:
        return json.loads(Path(spend_file).read_text())
    except (OSError, ValueError):
        return {}


def spend_line(spend_file) -> str:
    d = spend(spend_file)
    inflight = sum(v[1] for v in (d.get("reserved") or {}).values())
    return (f"RELAY_SPEND spent=${d.get('spent_usd', 0.0):.2f} in_flight<=${inflight:.2f} cap=${d.get('cap_usd', 0.0):.2f} "
            f"calls={d.get('calls', 0)} refused={d.get('refused', 0)}")


def watch_spend(spend_file, interval: float = 300) -> threading.Event:
    """Print the run's spend (spend_line) every `interval` seconds to the job log until the returned event is set."""
    stop = threading.Event()

    def loop():
        while not stop.wait(interval):
            print(spend_line(spend_file), flush=True)
    threading.Thread(target=loop, daemon=True).start()
    return stop


def start_relay(provider: str, model: str, effort: str, max_usd, spend_file,
                upstream: str | None = None) -> tuple[subprocess.Popen, str]:
    """relay.py on this machine's loopback for a frontier row (AutomationBench runs Pi on the orchestrator itself, with no
    sandbox). Returns the process and the base URL for Pi (…/v1). The key goes through a 0600 file the relay deletes."""
    key, _ = api_key(provider)
    env = {**os.environ, **relay_env(provider, effort, max_usd, spend_file),
           "HF_RELAY_STATS": str(Path(spend_file).with_suffix(".relay-stats.json"))}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    fd, tok = tempfile.mkstemp(prefix=".hf-relay-")
    with os.fdopen(fd, "w") as f:
        f.write(key)
    proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("relay.py")), str(port),
                             upstream or PROVIDERS[provider]["host"], model, "", tok], env=env, start_new_session=True)
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError(f"frontier relay exited with {proc.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return proc, f"http://127.0.0.1:{port}/v1"
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("frontier relay did not start")
