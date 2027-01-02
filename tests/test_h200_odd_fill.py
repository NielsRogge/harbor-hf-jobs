"""Odd fill (user standing rule, 2026-12-31): one waiting 1-GPU RTX spec on a single free H200 while h200x2 specs wait."""
import sys
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_queue as q


def spec(name, flavor, **kw):
    return dict(labels={"queue": "suite__" + name, "harbor-orchestrator": "bench"}, flavor=flavor,
                image="worker", command=["run"], env=dict(JOB_NAME=name), **kw)


def live_job(name, labels=None):
    return Obj(id="j-" + name, labels=dict({"queue": "suite__" + name}, **(labels or {})),
               status=Obj(stage="RUNNING"), created_at=1)


def run(monkeypatch, capsys, specs, used, live=()):
    by_queue = {j.labels["queue"]: [j] for j in live}
    monkeypatch.setattr(q, "snapshot", lambda api, specs: (dict(used), by_queue))
    monkeypatch.setattr(q, "state_of", lambda s, bq: "live" if s["labels"]["queue"] in bq else "pending")
    api = Mock()
    q.cycle(api, specs, dry=True)
    api.run_job.assert_not_called()
    return [l.split("DRY launch ", 1)[1] for l in capsys.readouterr().out.splitlines() if "DRY launch" in l]


X2 = spec("x2", "h200x2")
RTX1, RTX2 = spec("rtx1", "rtx-pro-6000"), spec("rtx2", "rtx-pro-6000")


def test_one_rtx_spec_fills_the_odd_h200(monkeypatch, capsys):
    out = run(monkeypatch, capsys, [X2, RTX1, RTX2], {"h200": 49, "rtx-pro-6000": 15})
    assert out == ["suite__rtx1 h200"]


def test_labelled_and_never_over_the_cap(monkeypatch, capsys):
    seen = []
    orig = q.say
    monkeypatch.setattr(q, "say", lambda *a: (seen.append(a), orig(*a)))
    run(monkeypatch, capsys, [X2, RTX1], {"h200": 50, "rtx-pro-6000": 15})
    assert not any(a and a[0] == "DRY launch" for a in seen)


@pytest.mark.parametrize("limit, active, fills", [(2, 0, True), (2, 1, True), (2, 2, False), (1, 1, False)])
def test_at_most_odd_fill_max_jobs_at_a_time(monkeypatch, capsys, limit, active, fills):
    monkeypatch.setattr(q, "ODD_FILL_MAX", limit)
    names = [f"done{i}" for i in range(active)]
    out = run(monkeypatch, capsys, [X2, *(spec(n, "rtx-pro-6000") for n in names), RTX1], {"h200": 49, "rtx-pro-6000": 15},
              live=[live_job(n, {q.ODD_FILL_LABEL: "1"}) for n in names])
    assert out == (["suite__rtx1 h200"] if fills else [])


def test_the_limit_holds_within_one_cycle(monkeypatch, capsys):
    """Three free H200s and only an h200x4 spec waiting: two odd fills, not three."""
    assert q.ODD_FILL_MAX == 2
    out = run(monkeypatch, capsys, [spec("x4", "h200x4"), RTX1, RTX2, spec("rtx3", "rtx-pro-6000")], {"h200": 47, "rtx-pro-6000": 15})
    assert out == ["suite__rtx1 h200", "suite__rtx2 h200"]


def test_an_unlabelled_spill_does_not_block_it(monkeypatch, capsys):
    done = spec("done", "rtx-pro-6000")
    out = run(monkeypatch, capsys, [X2, done, RTX1], {"h200": 49, "rtx-pro-6000": 15}, live=[live_job("done")])
    assert out == ["suite__rtx1 h200"]


def test_two_free_h200s_go_to_the_x2_spec(monkeypatch, capsys):
    out = run(monkeypatch, capsys, [X2, RTX1], {"h200": 48, "rtx-pro-6000": 15})
    assert out == ["suite__x2 h200x2"]


def test_a_waiting_single_h200_spec_takes_it_instead(monkeypatch, capsys):
    one = spec("one", "h200")
    out = run(monkeypatch, capsys, [X2, RTX1, one], {"h200": 49, "rtx-pro-6000": 15})
    assert out == ["suite__one h200"]


@pytest.mark.parametrize("other", [spec("rtx2x", "rtx-pro-6000x2"), spec("dfr", "rtx-pro-6000", defer=True)])
def test_no_multi_gpu_or_deferred_spec(monkeypatch, capsys, other):
    out = run(monkeypatch, capsys, [X2, other], {"h200": 49, "rtx-pro-6000": 15})
    assert out == []


def test_not_while_rtx_has_room_or_a_priority_h200_spec_waits(monkeypatch, capsys):
    assert run(monkeypatch, capsys, [X2, RTX1], {"h200": 49, "rtx-pro-6000": 14}) == ["suite__rtx1 rtx-pro-6000"]
    pri = spec("pri", "h200x2", priority=True)
    assert run(monkeypatch, capsys, [pri, RTX1], {"h200": 49, "rtx-pro-6000": 15}) == []


def test_switch_off(monkeypatch, capsys):
    monkeypatch.setattr(q, "ODD_FILL", False)
    assert run(monkeypatch, capsys, [X2, RTX1], {"h200": 49, "rtx-pro-6000": 15}) == []


def test_launch_carries_the_label(monkeypatch):
    monkeypatch.setattr(q, "snapshot", lambda api, specs: ({"h200": 49, "rtx-pro-6000": 15}, {}))
    monkeypatch.setattr(q, "live_gpus", lambda api: {"h200": 49, "rtx-pro-6000": 15})
    monkeypatch.delenv("QUEUE_B64", raising=False)
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setattr(q.time, "sleep", lambda s: None)
    api = Mock()
    api.run_job.return_value = Obj(id="new")
    q.cycle(api, [X2, RTX1])
    (call,) = api.run_job.call_args_list
    assert call.kwargs["flavor"] == "h200" and call.kwargs["labels"][q.ODD_FILL_LABEL] == "1"
    assert call.kwargs["labels"]["queue"] == "suite__rtx1" and RTX1["labels"].get(q.ODD_FILL_LABEL) is None


# Odd fill by an H200 filler (coordinator 2027-01-02, verify 02:08): the 1-GPU deferred "fill" specs (hle-rep2 / hle-rep3) take
# a single free H200 that the waiting h200x2 specs cannot use, ahead of the RTX odd fill, inside the same ODD_FILL_MAX.
FILL1, FILL2 = spec("fill1", "h200", defer=True, fill=True), spec("fill2", "h200", defer=True, fill=True)


def test_filler_takes_the_odd_h200_before_the_rtx_odd_fill(monkeypatch, capsys):
    out = run(monkeypatch, capsys, [X2, RTX1, FILL1], {"h200": 49, "rtx-pro-6000": 15})
    assert out == ["suite__fill1 h200"]


def test_filler_takes_it_with_rtx_room_left(monkeypatch, capsys):
    # RTX has room: the RTX spec runs on RTX and the filler takes the odd H200
    out = run(monkeypatch, capsys, [X2, RTX1, FILL1], {"h200": 49, "rtx-pro-6000": 14})
    assert out == ["suite__rtx1 rtx-pro-6000", "suite__fill1 h200"]


@pytest.mark.parametrize("limit, active, fills", [(2, 0, True), (2, 1, True), (2, 2, False), (1, 1, False)])
def test_filler_counts_in_odd_fill_max(monkeypatch, capsys, limit, active, fills):
    monkeypatch.setattr(q, "ODD_FILL_MAX", limit)
    names = [f"done{i}" for i in range(active)]
    out = run(monkeypatch, capsys, [X2, *(spec(n, "h200", defer=True, fill=True) for n in names), FILL1],
              {"h200": 49, "rtx-pro-6000": 15}, live=[live_job(n, {q.ODD_FILL_LABEL: "1"}) for n in names])
    assert out == (["suite__fill1 h200"] if fills else [])


def test_fillers_and_rtx_share_the_limit_within_one_cycle(monkeypatch, capsys):
    """Three free H200s, only an h200x4 spec waiting: two odd fills in all, both fillers, no RTX odd fill."""
    out = run(monkeypatch, capsys, [spec("x4", "h200x4"), RTX1, RTX2, FILL1, FILL2, spec("fill3", "h200", defer=True, fill=True)],
              {"h200": 47, "rtx-pro-6000": 15})
    assert out == ["suite__fill1 h200", "suite__fill2 h200"]


def test_rtx_odd_fill_once_no_filler_waits(monkeypatch, capsys):
    done = spec("fill0", "h200", defer=True, fill=True)
    out = run(monkeypatch, capsys, [X2, done, RTX1], {"h200": 49, "rtx-pro-6000": 15},
              live=[live_job("fill0", {q.ODD_FILL_LABEL: "1"})])
    assert out == ["suite__rtx1 h200"]


@pytest.mark.parametrize("used", [48, 50])
def test_filler_not_when_the_x2_spec_fits_or_no_h200_is_free(monkeypatch, capsys, used):
    out = run(monkeypatch, capsys, [X2, FILL1], {"h200": used, "rtx-pro-6000": 15})
    assert out == (["suite__x2 h200x2"] if used == 48 else [])


@pytest.mark.parametrize("other", [spec("low", "h200", defer=True), spec("fillx2", "h200x2", defer=True, fill=True)])
def test_only_1_gpu_fillers(monkeypatch, capsys, other):
    # a deferred non-filler or a 2-GPU filler still waits for the h200x2 spec
    assert run(monkeypatch, capsys, [X2, other], {"h200": 49, "rtx-pro-6000": 15}) == []


def test_filler_not_while_a_single_h200_spec_waits_or_switched_off(monkeypatch, capsys):
    assert run(monkeypatch, capsys, [X2, spec("one", "h200"), FILL1], {"h200": 49, "rtx-pro-6000": 15}) == ["suite__one h200"]
    pri = spec("pri", "h200x2", priority=True)
    assert run(monkeypatch, capsys, [pri, FILL1], {"h200": 49, "rtx-pro-6000": 15}) == []
    monkeypatch.setattr(q, "ODD_FILL", False)
    assert run(monkeypatch, capsys, [X2, FILL1], {"h200": 49, "rtx-pro-6000": 15}) == []


def test_filler_launch_carries_the_label(monkeypatch):
    monkeypatch.setattr(q, "snapshot", lambda api, specs: ({"h200": 49, "rtx-pro-6000": 15}, {}))
    monkeypatch.setattr(q, "live_gpus", lambda api: {"h200": 49, "rtx-pro-6000": 15})
    monkeypatch.delenv("QUEUE_B64", raising=False)
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setattr(q.time, "sleep", lambda s: None)
    api = Mock()
    api.run_job.return_value = Obj(id="new")
    q.cycle(api, [X2, RTX1, FILL1])
    (call,) = api.run_job.call_args_list
    assert call.kwargs["flavor"] == "h200" and call.kwargs["labels"][q.ODD_FILL_LABEL] == "1"
    assert call.kwargs["labels"]["queue"] == "suite__fill1" and FILL1["labels"].get(q.ODD_FILL_LABEL) is None
