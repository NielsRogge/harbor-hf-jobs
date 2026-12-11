"""Stop a run's Modal sandboxes (SANDBOX_BACKEND=modal).

    python -m harbor_hf.modal_cleanup <app name>

Every run has its own Modal App (harbor_hf.run.modal_app), so terminating everything still running
in that App stops exactly that run's sandboxes. run.py calls this when Harbor exits, also when the
orchestrator Job is cancelled (SIGTERM). Without it, a cancelled run's sandboxes kept running until
Modal's lifetime limit: on 2026-12-07 one cancelled codex pilot's sandboxes ran for ~8.5 h and cost
~$114 (docs/HANDOFF.md, "Modal cost"). The per-sandbox timeouts set in run.environment_config are
the backstop for when this never runs (e.g. SIGKILL).
"""

from __future__ import annotations

import sys


def terminate_app_sandboxes(app_name: str) -> int:
    """Terminate every sandbox still running in `app_name`. Returns how many were terminated."""
    import modal

    try:
        app = modal.App.lookup(app_name)
    except modal.exception.NotFoundError:
        return 0
    n = 0
    for sb in modal.Sandbox.list(app_id=app.app_id):
        try:
            sb.terminate()
            n += 1
        except Exception as e:  # keep going: one failure must not leave the rest running
            print(f"MODAL_CLEANUP could not terminate {sb.object_id}: {e}", flush=True)
    return n


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit(__doc__)
    n = terminate_app_sandboxes(args[0])
    print(f"MODAL_CLEANUP terminated {n} sandbox(es) in app {args[0]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
