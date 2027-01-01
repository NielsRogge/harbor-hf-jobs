"""H200 filler (coordinator 2027-01-01 ~23:55; user: HLE Diamond 3 attempts on the ranked rows): the HLE repeats are deferred, so
they launch after all other H200 work, but a free H200 takes them before an RTX spec spills onto it."""
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_queue as q
from scripts import queue_suites as qs


def spec(name, flavor, **kw):
    return dict(labels={"queue": "suite__" + name, "harbor-orchestrator": "bench"}, flavor=flavor,
                image="worker", command=["run"], env=dict(JOB_NAME=name), **kw)


def run(monkeypatch, capsys, specs, used):
    monkeypatch.setattr(q, "snapshot", lambda api, specs: (dict(used), {}))
    monkeypatch.setattr(q, "state_of", lambda s, bq: "pending")
    api = Mock()
    q.cycle(api, specs, dry=True)
    api.run_job.assert_not_called()
    return [l.split("DRY launch ", 1)[1] for l in capsys.readouterr().out.splitlines() if "DRY launch" in l]


RTX = spec("rtx", "rtx-pro-6000")
FILL = spec("fill", "h200", defer=True, fill=True)
LOW = spec("low", "h200", defer=True)
IDX = spec("idx", "h200")


def test_filler_takes_the_free_h200_before_the_spill(monkeypatch, capsys):
    assert run(monkeypatch, capsys, [RTX, FILL], {"h200": 49, "rtx-pro-6000": 15}) == ["suite__fill h200"]


def test_without_a_filler_the_rtx_spec_still_spills(monkeypatch, capsys):
    assert run(monkeypatch, capsys, [RTX, LOW], {"h200": 49, "rtx-pro-6000": 15}) == ["suite__rtx h200"]


def test_h200_index_work_first_then_deferred_then_filler(monkeypatch, capsys):
    # request order as submitted: the HLE repeats come last
    out = run(monkeypatch, capsys, [IDX, RTX, LOW, FILL], {"h200": 48, "rtx-pro-6000": 15})
    assert out == ["suite__idx h200"]  # deferred specs wait while a non-deferred one of their kind is pending this cycle
    assert run(monkeypatch, capsys, [RTX, LOW, FILL], {"h200": 48, "rtx-pro-6000": 15}) == ["suite__low h200", "suite__fill h200"]


def test_no_launch_over_the_cap(monkeypatch, capsys):
    assert run(monkeypatch, capsys, [RTX, FILL], {"h200": 50, "rtx-pro-6000": 15}) == []


def test_hle_repeats_are_fillers():
    for a in (2, 3):
        c = qs.SUITES[f"hle-rep{a}"]
        assert c["defer"] and c["fill"]
    assert not any(c.get("fill") for n, c in qs.SUITES.items() if not n.startswith("hle-rep"))
