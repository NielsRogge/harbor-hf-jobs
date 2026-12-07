"""PLE scoring (kept for existing commands); the generic version is harbor_hf.scoring.

    python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces \
        JOB_A JOB_B ... [--prefer JOB_X:task1,task2] [--extra JOB_Y:task] [--drop JOB:task=value]

Same as `python -m harbor_hf.scoring --benchmark ple ...`.
"""

from __future__ import annotations

import sys

from harbor_hf import scoring


def main() -> None:
    scoring.main(["--benchmark", "ple", *sys.argv[1:]])


if __name__ == "__main__":
    main()
