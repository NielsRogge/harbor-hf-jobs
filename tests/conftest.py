"""Tests that drive gpu_queue.cycle with a mock HfApi get an empty, already-read stop list (no Hub read, no cold-start
wait); tests/test_stop_list.py sets its own."""
import sys

import pytest


@pytest.fixture(autouse=True)
def _empty_stop_list():
    mods = [m for m in (sys.modules.get("gpu_queue"), sys.modules.get("scripts.gpu_queue")) if m and hasattr(m, "StopList")]
    for m in mods:
        m.STOP = m.StopList(fetch=lambda known: ("test", {}), log=lambda *a: None)
        m.STOP.refresh(force=True)
    yield
    for m in mods:
        m.STOP = None
