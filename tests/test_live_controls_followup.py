"""Follow-up to PR #261 (user 2026-12-28 ~20:10): 60 s cycle, loud PAUSED lines, verify warnings, and the four-source live
queue (CPU API specs, Puli side controllers)."""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import consolidate_queue as c  # noqa: E402
import gpu_queue as q  # noqa: E402
from scripts.verify import logic as L  # noqa: E402


def source(name, flavor):
    spec = dict(labels={"queue": name, "harbor-orchestrator": "automationbench"}, namespace=q.NS,
                env={"JOB_NAME": name, "TRACES_REPO": "OpenEvals/test"}, secrets=["HF_TOKEN"], flavor=flavor)
    env = dict(H200_CAP="50", RTX_CAP="15", CODE_B64_0=name, QUEUE_B64=c.pack(json.dumps({"suite": [spec]}).encode()))
    return Obj(id=name, labels={"gpu-queue-controller": "1"}, environment=env, flavor="cpu-basic")


def test_merge_keeps_cpu_api_specs_and_still_refuses_other_flavors():
    queues, _ = c.merge([source("a", "h200"), source("b", "cpu-basic"), source("c", "rtx-pro-6000x2")])
    assert [s["flavor"] for s in queues["suite"]] == ["h200", "cpu-basic", "rtx-pro-6000x2"]
    for bad in ("l40s", "a100-large", None):
        try:
            c.merge([source("x", bad)])
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_defaults():
    assert os.environ.get("CYCLE") or q.CYCLE == 60
    assert os.environ.get("STOP_LIST_MAX_AGE") or 30 <= q.STOP_MAX_AGE <= 60


def test_stage_sends_cycle_60():
    api = Mock()
    api.list_jobs.return_value = [Obj(id="a", labels={}, flavor="cpu-basic")]
    api.run_job.return_value = Obj(id="new")
    with patch.object(c, "read_sources", return_value=[source("a", "h200")]), patch.dict(os.environ, HF_TOKEN="x", CYCLE="20"), \
            patch("builtins.print"):
        c.stage(api, ["a"])
    env = api.run_job.call_args.kwargs["env"]
    assert env["CYCLE"] == "60" and env["QUEUE_CONTROL_VERSION"] == "1"


def test_side_controllers_are_not_ours():
    api = Mock()
    api.list_jobs.return_value = [Obj(id="1", labels={"queue-suites": "consolidated"}),
                                  Obj(id="2", labels={"queue-suites": "puli-tb21-pi_puli-deepswe-pi"})]
    assert q.controllers(api) == {"1"}


def test_paused_line_every_cycle_while_unreadable():
    api = Mock()
    api.list_jobs.return_value = []
    lines = []
    q.STOP = q.StopList(fetch=Mock(side_effect=RuntimeError("503")), log=lambda *a: None)
    try:
        with patch.object(q, "say", side_effect=lambda *a: lines.append(" ".join(map(str, a)))):
            for _ in range(3):
                assert q.cycle(api, [dict(labels={"queue": "s__a"}, flavor="h200", env={})]) is True
    finally:
        q.STOP = None
    paused = [x for x in lines if x.startswith("PAUSED: stop list unreadable since ")]
    assert len(paused) == 3 and "RuntimeError: 503" in paused[0]
    api.run_job.assert_not_called()


def test_paused_line_on_bad_live_queue_file():
    api = Mock()
    api.list_jobs.return_value = []
    rt = Mock(channel="chan", ack=None)
    rt.resolve.side_effect = ValueError("Invalid live queue fields")
    lines = []
    q.STOP = q.StopList(fetch=lambda known: ("v1", {}), log=lambda *a: None)
    try:
        with patch.object(q, "say", side_effect=lambda *a: lines.append(" ".join(map(str, a)))):
            assert q.cycle(api, [], rt=rt) is True
    finally:
        q.STOP = None
    assert any(x.startswith("PAUSED: live queue file queues/chan.json") for x in lines)


NOW = datetime(2026, 12, 28, 21, 0, tzinfo=timezone.utc)


def test_controls_verdict():
    assert L.controls_verdict(["2026-12-28 20:59:00 H200 50/50  RTX 15/15  queue: ..."], NOW) == []
    log = ["2026-12-28 20:40:00 H200 50/50  RTX 15/15  queue: ...",
           "2026-12-28 20:45:00 PAUSED: stop list unreadable since 2026-12-28 20:45:00 UTC: x",
           "2026-12-28 20:59:00 PAUSED: stop list unreadable since 2026-12-28 20:45:00 UTC: x"]
    [(st, text)] = L.controls_verdict(log, NOW)
    assert st == L.WARN and "15 min" in text
    [(st, _)] = L.controls_verdict(log[:1] + ["2026-12-28 20:55:00 PAUSED: stop list unreadable since t: x"], NOW)
    assert st == L.INFO


def test_ack_verdict():
    log = ["2026-12-28 20:00:00 QUEUE_ACK job1 abc123"]
    assert L.ack_verdict(log, "job1", "abc123", None, NOW)[0] == L.PASS
    assert L.ack_verdict(log, "job1", "def456", NOW - timedelta(minutes=1), NOW)[0] == L.INFO
    assert L.ack_verdict(log, "job1", "def456", NOW - timedelta(minutes=10), NOW)[0] == L.WARN
