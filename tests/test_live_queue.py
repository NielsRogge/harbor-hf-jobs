"""Offline regression tests for controller polling, live edits and stop acknowledgement."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_queue as q
import queue_control as cli
import stop_list as sl
from scripts import live_queue as live


def spec(name):
    return dict(labels={"queue": "suite__" + name, "harbor-orchestrator": "bench"},
                namespace=q.NS, secrets=["HF_TOKEN"], image="worker", command=["run"],
                flavor="h200", env=dict(JOB_NAME=name, TRACES_REPO="OpenEvals/test",
                                         GIT_REF="a"*40, CODE_B64_0="pinned"))


def job(stage, jid="j"):
    return Obj(id=jid, labels=spec("first")["labels"], status=Obj(stage=stage),
               flavor="h200x2", created_at=1)


@pytest.mark.parametrize("error", [LocalEntryNotFoundError, RemoteEntryNotFoundError])
def test_stop_download_failure_retries_same_revision(tmp_path, error):
    path = tmp_path / "stop.json"
    path.write_text('{"rows":["first"]}')
    api = Mock()
    api.dataset_info.side_effect = [Obj(sha=s, private=True) for s in ("v1", "v2", "v2")]
    api.hf_hub_download.side_effect = [path, error("missing", response=Mock(headers={})) if error is RemoteEntryNotFoundError else error("missing"), path]
    st = q.StopList(api)
    st.refresh(force=True)
    st.refresh(force=True)
    assert st.blocking() and st.sha == "v1" and st.why(spec("first"))
    st.refresh(force=True)
    assert not st.blocking() and st.sha == "v2"
    assert api.hf_hub_download.call_count == 3


def test_history_refresh_and_active_reconciliation():
    api = Mock()
    api.list_jobs.side_effect = [[job("RUNNING")], [job("RUNNING")], [], [], [job("COMPLETED")], []]
    api.inspect_job.return_value = job("COMPLETED")
    history = live.History(clock=Mock(side_effect=[1, 21, 41, 905]))
    s = spec("first")
    used, _ = history.snapshot(api, [s], q)
    assert used["h200"] == 2
    for _ in range(3):
        used, groups = history.snapshot(api, [s], q)
        assert not used["h200"] and q.state_of(s, groups) == "completed"
    api.inspect_job.assert_called_once_with(namespace=q.NS, job_id="j")
    calls = [c.kwargs for c in api.list_jobs.call_args_list]
    assert sum("labels" in c for c in calls) == 2
    assert sum("status" in c for c in calls) == 4


def test_invisible_launch_blocks_dispatch_and_preserves_id():
    api = Mock()
    api.list_jobs.return_value = []
    api.inspect_job.return_value = job("SCHEDULING")
    history = live.History()
    history.submitted.add("j")
    with pytest.raises(RuntimeError):
        history.snapshot(api, [spec("first")], q)
    assert history.submitted == {"j"}


def test_no_unfiltered_scan_even_for_legacy_rows():
    api = Mock()
    api.list_jobs.return_value = []
    q.snapshot(api, [], count=False)
    api.list_jobs.assert_not_called()
    q.snapshot(api, [{"labels": {"queue": "key"}}], count=False)
    api.list_jobs.assert_called_once_with(namespace=q.NS, labels={"queue": "key"})


def test_signed_append_priority_and_tamper():
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes_raw().hex()
    original = spec("first")
    config = {"priority": {"suite__second": True}}
    cli.append(config, "ch", [spec("second")], key)
    assert "CODE_B64" not in json.dumps(config)
    result = live.apply([original], config, "ch", pub, q)
    assert result[1]["priority"] and result[1]["env"]["CODE_B64_0"] == "pinned"
    assert original == spec("first")
    with pytest.raises(InvalidSignature):
        live.apply([original], config, "other", pub, q)
    config["add"]["suite__second"]["spec"]["command"] = ["modified"]
    with pytest.raises(InvalidSignature):
        live.apply([original], config, "ch", pub, q)


@pytest.mark.parametrize("field,value", [("GIT_REF", "b"*40), ("JOB_NAME", "first"), ("TRACES_REPO", "other/test")])
def test_reject_bad_additions(field, value):
    key = Ed25519PrivateKey.generate()
    second = spec("second")
    second["env"][field] = value
    config = {}
    cli.append(config, "ch", [second], key)
    with pytest.raises(ValueError):
        live.apply([spec("first")], config, "ch", key.public_key().public_bytes_raw().hex(), q)


def test_new_revision_during_capacity_check_aborts_plan(monkeypatch):
    clock = Mock(side_effect=[1, 200])
    st = q.StopList(fetch=Mock(side_effect=[("a", {}), ("b", {"rows": ["first"]})]), clock=clock)
    monkeypatch.setattr(q, "STOP", st)
    api = Mock()
    api.list_jobs.return_value = []
    assert q.cycle(api, [spec("first")])
    api.run_job.assert_not_called()


def test_ack_and_live_priority_dry_run_never_acknowledges(monkeypatch, capsys):
    monkeypatch.setenv("HF_JOB_ID", "me")
    monkeypatch.delenv("QUEUE_B64", raising=False)
    rt = live.Runtime("me", "")
    api = Mock()
    api.list_jobs.return_value = []
    base = [spec("first"), spec("second")]
    with patch.object(live, "read", return_value={"priority": {"suite__second": True}}), \
            patch.object(q, "launch", side_effect=["j1", "j2"]) as launch:
        q.cycle(api, base, dry=True, rt=rt)
        assert "QUEUE_ACK" not in capsys.readouterr().out
        q.cycle(api, base, rt=rt)
        assert "QUEUE_ACK me test" in capsys.readouterr().out
        assert launch.call_args_list[0].args[1]["env"]["JOB_NAME"] == "second"
        assert rt.history.submitted == {"j1", "j2"}
        api.cancel_job.assert_not_called()


def test_cancel_rejects_stale_ack_and_changed_revision():
    api = Mock()
    args = Obj(row="first", key=None, suite=None, prefix=None, dry_run=False, timeout=0, force=False, sandboxes=False)
    api.list_jobs.return_value = [job("RUNNING")]
    with patch.object(q, "controllers", return_value={"me"}), patch.object(sl, "read", return_value=("b", {"rows": {"first": {}}})):
        api.fetch_job_logs.return_value = ["QUEUE_ACK me a"]
        with pytest.raises(SystemExit):
            sl.cmd_cancel(api, args)
        api.fetch_job_logs.return_value = ["QUEUE_ACK me b"]
        api.dataset_info.side_effect = [Obj(sha="b"), Obj(sha="c")]
        with pytest.raises(SystemExit):
            sl.cmd_cancel(api, args)
        api.cancel_job.assert_not_called()
        api.dataset_info.side_effect = [Obj(sha="b"), Obj(sha="b")]
        sl.cmd_cancel(api, args)
        api.cancel_job.assert_called_once_with(namespace=q.NS, job_id="j")


def test_unknown_submission_outcome_forces_history(monkeypatch):
    monkeypatch.delenv("QUEUE_B64", raising=False)
    api = Mock()
    api.list_jobs.return_value = []
    rt = live.Runtime(None, "")
    with patch.object(q, "launch", side_effect=TimeoutError):
        with pytest.raises(TimeoutError):
            q.cycle(api, [spec("first")], rt=rt)
    assert rt.history.until == 0
    api.list_jobs.side_effect = [[job("COMPLETED")], []]
    assert not q.cycle(api, [spec("first")], rt=rt)
    api.run_job.assert_not_called()


def test_priority_conflict_reloads_and_merges():
    from huggingface_hub.errors import HfHubHTTPError
    api = Mock()
    api.upload_file.side_effect = [HfHubHTTPError("conflict", response=Mock(headers={}, status_code=409)), Obj(oid="c")]
    with patch.object(cli, "controller", return_value=([spec("first"), spec("second")], "ch", "")), \
            patch.object(q, "controllers", return_value={"me"}), \
            patch.object(q, "stop_fetch_hub", side_effect=[("a", {}), ("b", {})]), \
            patch.object(live, "read", side_effect=[{}, {"priority": {"suite__second": True}}]):
        cli.edit(api, "me", lambda cfg, ch: cfg.setdefault("priority", {}).update(suite__first=False))
    upload = api.upload_file.call_args.kwargs
    assert upload["parent_commit"] == "b"
    assert json.loads(upload["path_or_fileobj"])["priority"] == {"suite__first": False, "suite__second": True}


def test_dynamic_work_joins_next_cycle_and_respects_stop(monkeypatch):
    monkeypatch.setenv("QUEUE_CHANNEL", "ch")
    monkeypatch.delenv("QUEUE_B64", raising=False)
    key = Ed25519PrivateKey.generate()
    rt = live.Runtime("ch", key.public_key().public_bytes_raw().hex())
    config = {}
    cli.append(config, "ch", [spec("second")], key)
    api = Mock()
    api.list_jobs.return_value = []
    st = q.StopList(fetch=Mock(side_effect=[("a", {"rows": ["first"]}), ("b", {"rows": ["first"]})]))
    monkeypatch.setattr(q, "STOP", st)
    with patch.object(live, "read", side_effect=[{}, config]), patch.object(q, "launch", return_value="j") as launch:
        assert q.cycle(api, [spec("first")], rt=rt)
        launch.assert_not_called()
        assert q.cycle(api, [spec("first")], rt=rt)
        launch.assert_called_once_with(api, spec("second"))
        api.cancel_job.assert_not_called()


@pytest.mark.parametrize("held", [True, False])
def test_provider_job_preserves_hold(held):
    key = Ed25519PrivateKey.generate()
    second = spec("second")
    second.update(flavor="cpu-basic", off=held)
    second["env"]["PROVIDER"] = "provider"
    config = {}
    cli.append(config, "ch", [second], key)
    pub = key.public_key().public_bytes_raw().hex()
    if held:
        with pytest.raises(ValueError):
            live.apply([spec("first")], config, "ch", pub, q)
    else:
        assert live.apply([spec("first")], config, "ch", pub, q)[1] == second
