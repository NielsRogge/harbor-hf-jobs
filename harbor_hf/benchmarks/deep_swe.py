"""DeepSWE task fixes, applied to the downloaded tasks before every run (profile `prepare`).

Three tasks cannot be passed as published (datacurve/deep-swe @ 6d6f134): their existing
("base") tests already fail in the task image at the base commit, with no agent changes
(checked with AGENT=nop), so even the reference solution scores 0. Each fix is a few lines
added to tests/test.sh right after the hidden test patch is applied, i.e. only in the grading
phase. They follow the fixes proposed upstream:

- narwhals-rolling-window-suite, skrub-duration-encoding: the images ship polars >= 1.40, which
  deprecates the dataframe interchange protocol; the tests turn that DeprecationWarning into an
  error. Pin polars < 1.40 (datacurve-ai/deep-swe#11, #30). Needs the verifier's network
  (HF_JOBS_VERIFIER_NETWORK=public, the deep-swe default).
- langchain-request-coalescing: a stored syrupy snapshot predates langchain-core's
  `output_version` field. Update those snapshots (datacurve-ai/deep-swe#17).

Scores with these fixes are on "DeepSWE @ 6d6f134 + harbor-hf-jobs fixes", not the published set.
"""

from __future__ import annotations

from pathlib import Path

ANCHOR = 'log "test.patch applied"\n'

_PIN_POLARS = """\
# harbor-hf-jobs fix: the image's polars >= 1.40 fails the base tests (DeprecationWarning).
log "harbor-hf-jobs fix: pinning polars<1.40"
PY="$(command -v python || command -v python3)"
"$PY" -m pip install -q --disable-pip-version-check 'polars<1.40' \\
    || { log "ERROR: could not pin polars<1.40"; exit 8; }
"""

_LANGCHAIN_SNAPSHOT = """\
# harbor-hf-jobs fix: stale snapshots from before langchain-core's output_version field
# (all 14 FakeListChatModel reprs in test_runnable.ambr at the base commit).
log "harbor-hf-jobs fix: updating the FakeListChatModel snapshots"
SNAP=/app/libs/core/tests/unit_tests/runnables/__snapshots__/test_runnable.ambr
grep -q "FakeListChatModel(responses=" "$SNAP" \\
    || { log "ERROR: no FakeListChatModel snapshot in $SNAP"; exit 8; }
sed -i "s/FakeListChatModel(responses=/FakeListChatModel(output_version=None, responses=/g" "$SNAP"
"""

FIXES: dict[str, str] = {
    "narwhals-rolling-window-suite": _PIN_POLARS,
    "skrub-duration-encoding": _PIN_POLARS,
    "langchain-request-coalescing": _LANGCHAIN_SNAPSHOT,
}


def prepare(task_root: Path, task_ids: list[str], ctx: dict) -> Path:
    for task in task_ids:
        fix = FIXES.get(task)
        if fix is None:
            continue
        test_sh = task_root / task / "tests" / "test.sh"
        text = test_sh.read_text()
        if "harbor-hf-jobs fix" in text:
            continue  # already applied (a reused download)
        if text.count(ANCHOR) != 1:
            raise SystemExit(f"{task}: cannot place the fix in tests/test.sh (anchor {ANCHOR!r} "
                             "not found exactly once); the task changed upstream")
        test_sh.write_text(text.replace(ANCHOR, ANCHOR + fix))
        print(f"Applied harbor-hf-jobs fix to {task}")
    return task_root
