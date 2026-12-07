"""Modal sandbox cost per run, from Modal's workspace billing report (SANDBOX_BACKEND=modal).

    python -m harbor_hf.modal_cost <run job name>... [--since 2026-12-07] [--json]

Each run's sandboxes live in their own Modal App, named after the run (harbor_hf.run.modal_app),
so the run's cost is the App's cost. Needs MODAL_TOKEN_ID/MODAL_TOKEN_SECRET (run it in a Job:
MODE=modal-cost RUN="<job> <job>..." scripts/launch_job.sh). Billing data lags by up to ~1 h.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from decimal import Decimal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--since", default=None, help="UTC date (default: 14 days ago)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    from modal.billing import workspace_billing_report

    start = (dt.datetime.fromisoformat(a.since) if a.since
             else dt.datetime.now(dt.UTC) - dt.timedelta(days=14)).replace(minute=0, second=0, microsecond=0)
    rows = workspace_billing_report(start=start, resolution="h", tag_names=["*"])
    apps = {r[:63]: r for r in a.runs}
    total: dict[str, Decimal] = defaultdict(Decimal)
    by_res: dict[str, dict[str, Decimal]] = defaultdict(lambda: defaultdict(Decimal))
    hours: dict[str, list] = defaultdict(list)
    for row in rows:
        get = row.get if isinstance(row, dict) else (lambda k, d=None: getattr(row, k, d))
        desc = get("description") or ""
        run = apps.get(desc)
        if run is None:
            continue
        total[run] += Decimal(get("cost") or 0)
        for k, v in (get("cost_by_resource") or {}).items():
            by_res[run][k] += Decimal(v)
        hours[run].append(get("interval_start"))
    out = {r: {"cost_usd": float(total[r]), "by_resource": {k: float(v) for k, v in by_res[r].items()},
               "first_hour": str(min(hours[r])) if hours[r] else None,
               "last_hour": str(max(hours[r])) if hours[r] else None} for r in a.runs}
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        for r, v in out.items():
            print(f"MODAL_COST {r} ${v['cost_usd']:.2f} {json.dumps({k: round(x, 2) for k, x in v['by_resource'].items()})} "
                  f"{v['first_hour']}..{v['last_hour']}")
        if not any(total.values()):
            print("No matching rows; App descriptions seen:",
                  sorted({(x.get('description') if isinstance(x, dict) else getattr(x, 'description', ''))
                          for x in rows})[:50])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
