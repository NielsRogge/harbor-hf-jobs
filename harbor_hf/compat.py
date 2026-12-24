"""Which tasks of a Harbor dataset the HF Jobs backend can run, and why not the others.

    python -m harbor_hf.compat <tasks dir>            # table of every task
    python -m harbor_hf.compat <tasks dir> --ids      # comma-separated runnable ids

Static check of each task's agent environment (``environment/``) and, for
``environment_mode = "separate"``, its verifier environment (``tests/``) against what
``HFJobsEnvironment`` supports: one sandbox per environment (no docker-compose
sidecars), an HF Jobs CPU or GPU flavor big enough, and a Dockerfile that can be replayed
(a base image that runs as non-root counts as root when HF_JOBS_BASE_IMAGES maps it to a
root copy, scripts/root_base_image.sh).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import tomllib
from pathlib import Path

from harbor_hf.dockerfile import _parse_dockerfile
from harbor_hf.dockerfile_replay import map_base_image
from harbor_hf.hf_flavors import cpu_flavor, gpu_flavor
from harbor_hf.image_files import image_user, is_image_ref

_USER_CACHE: dict[str, str | None] = {}

# Tasks that pass the static checks but fail on HF sandboxes at run time.
KNOWN_INCOMPATIBLE = {
    # Terminal-Bench 4.1: the verifier's app_worker.py chowns to a random uid up to
    # ~1e9 and drops to it; sandboxes can only map a limited uid range.
    "vba-userform-port": "verifier needs arbitrary uids (chown/setpriv to a random uid)",
    # Its verifier's isolated benchmark worker (rewardkit Worker + seccomp IPC restriction)
    # fails its setup in a sandbox (exit 70, no reward file).
    "distributed-dedup": "verifier's isolated benchmark worker can't be set up in a sandbox",
    # Terminal-Bench-Science 0.1.0: its one compose service is a sidecar (the evaluator the
    # agent queries over HTTP), not the main container, so the one-service exemption is wrong here.
    "noisy-blackbox-optimization": "sidecar service (public-evaluator) in its compose file",
    # Its verifier empties /tmp, /var/tmp and /dev/shm before grading; HF Jobs bind-mounts
    # /tmp/termination-log, which nobody in the sandbox can remove or unmount (EBUSY).
    "rdkit-ic-constraints": "verifier empties /tmp; the sandbox's /tmp/termination-log mount can't be removed",
    # Its Dockerfile doesn't build anywhere: the pinned glue-factory commit asks for
    # LightGlue by its unpinned git URL while requirements.txt pins another, and uv rejects both.
    "animal-reid": "upstream Dockerfile doesn't build (conflicting lightglue URLs in requirements)",
}


def _default_user(ref: str) -> str | None:
    if ref not in _USER_CACHE:
        try:
            _USER_CACHE[ref] = image_user(ref)
        except Exception as exc:  # e.g. Docker Hub rate limits: don't skip on a guess
            print(f"warning: could not read the default user of {ref}: {exc}", file=sys.stderr)
            _USER_CACHE[ref] = None
    return _USER_CACHE[ref]

_IGNORED = {"LABEL", "EXPOSE", "CMD", "ENTRYPOINT", "HEALTHCHECK", "STOPSIGNAL", "VOLUME",
            "MAINTAINER", "ENV", "ARG", "WORKDIR", "USER", "SHELL"}


def dockerfile_problems(path: Path) -> list[str]:
    instrs = _parse_dockerfile(path.read_text())
    problems = []
    froms = [i for i in instrs if i.op == "FROM"]
    if len(froms) != 1:
        problems.append(f"{len(froms)}-stage build")
    users = [i.args.split(":")[0].strip() for i in instrs if i.op == "USER"]
    if froms and users and users[0] in ("root", "0"):
        # `USER root` first means the base image runs as someone else; HF sandboxes
        # run as the image's user and cannot become root.
        ref = map_base_image(froms[0].args.split()[0])
        default = _default_user(ref)
        if default and default.split(":")[0] not in ("root", "0"):
            problems.append(f"base image runs as non-root user {default!r} (needs root)")
    for ins in instrs:
        if ins.op in _IGNORED or ins.op == "FROM":
            continue
        if ins.op == "RUN":
            if ins.args.startswith("--"):
                problems.append(f"RUN {ins.args.split()[0]}")
            elif re.search(r"<<-?\s*['\"]?[A-Za-z_]", ins.args):
                problems.append("RUN heredoc")
                break  # the heredoc body would be misread as instructions
        elif ins.op in ("COPY", "ADD"):
            for tok in (json.loads(ins.args) if ins.args.startswith("[") else shlex.split(ins.args)):
                if tok.startswith("--from="):
                    if ins.op == "ADD" or not is_image_ref(tok[7:]):
                        problems.append(f"{ins.op} {tok}")
                elif tok.startswith("--") and not tok.startswith(("--chown=", "--chmod=", "--link")):
                    problems.append(f"{ins.op} {tok}")
                elif "://" in tok:
                    problems.append(f"remote {ins.op}")
        else:
            problems.append(f"instruction {ins.op}")
    return problems


def env_problems(env_dir: Path, cfg: dict, what: str) -> list[str]:
    problems = []
    if (env_dir / "docker-compose.yaml").exists() or (env_dir / "docker-compose.yml").exists():
        problems.append(f"{what}: docker-compose (multi-container)")
    cpus, mem_gb = cfg.get("cpus", 1), cfg.get("memory_mb", 1024) / 1024
    if cfg.get("gpus"):
        if not gpu_flavor(int(cfg["gpus"]), cfg.get("gpu_types"), cpus, mem_gb):
            problems.append(f"{what}: no GPU flavor with {cfg['gpus']}x {cfg.get('gpu_types') or 'GPU'}, "
                            f"{cpus} vCPU / {mem_gb:.0f} GB")
    elif not cpu_flavor(cpus, mem_gb):
        problems.append(f"{what}: no flavor with {cpus} vCPU / {mem_gb:.0f} GB")
    dockerfile = env_dir / "Dockerfile"
    if dockerfile.exists():
        problems += [f"{what}: {p}" for p in dockerfile_problems(dockerfile)]
    elif not cfg.get("docker_image"):
        problems.append(f"{what}: no Dockerfile or docker_image")
    return problems


def task_problems(task_dir: Path) -> list[str]:
    if task_dir.name in KNOWN_INCOMPATIBLE:
        return [KNOWN_INCOMPATIBLE[task_dir.name]]
    cfg = tomllib.loads((task_dir / "task.toml").read_text())
    env_cfg = cfg.get("environment", {})
    problems = env_problems(task_dir / "environment", env_cfg, "agent env")
    ver = cfg.get("verifier", {})
    mode = ver.get("environment_mode") or ("separate" if ver.get("environment") else "shared")
    if mode == "separate":
        ver_cfg = {**env_cfg, **ver.get("environment", {})}
        tests = task_dir / "tests"
        if (tests / "Dockerfile").exists():
            problems += env_problems(tests, ver_cfg, "verifier env")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tasks_dir", type=Path)
    ap.add_argument("--ids", action="store_true", help="print runnable task ids only")
    args = ap.parse_args()
    ok, skipped = [], {}
    for task in sorted(p for p in args.tasks_dir.iterdir() if (p / "task.toml").exists()):
        problems = task_problems(task)
        (skipped.__setitem__(task.name, problems) if problems else ok.append(task.name))
    if args.ids:
        print(",".join(ok))
        return
    for name in ok:
        print(f"ok    {name}")
    for name, problems in skipped.items():
        print(f"skip  {name}: {'; '.join(dict.fromkeys(problems))}")
    print(f"{len(ok)} runnable, {len(skipped)} skipped", file=sys.stderr)


if __name__ == "__main__":
    main()
