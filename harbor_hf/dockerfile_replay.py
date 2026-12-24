"""Dockerfile replay state, argument expansion and stage selection."""

import json
import os
import re
import shlex
from dataclasses import dataclass, field

from harbor_hf.dockerfile import _Instr


def map_base_image(image: str) -> str:
    """The sandbox start image for a Dockerfile base image (HF_JOBS_BASE_IMAGES)."""
    for pair in os.environ.get("HF_JOBS_BASE_IMAGES", "").split(","):
        ref, sep, repl = pair.strip().partition("=")
        if sep and ref == image:
            return repl
    return image


class DockerfileReplayError(ValueError):
    pass


@dataclass
class BuildState:
    env: dict[str, str] = field(default_factory=dict)
    args: dict[str, str] = field(default_factory=dict)
    workdir: str = "/"
    user: str | None = None
    shell: list[str] | None = None  # SHELL ["/bin/bash", "-o", "pipefail", "-c"]
    # The base image's own environment: only for substituting e.g. $PATH in
    # `ENV PATH=/opt/venv/bin:$PATH` (the sandbox's processes inherit it already).
    image_env: dict[str, str] = field(default_factory=dict)


def json_array(args: str) -> list[str] | None:
    """Docker's exec form: the arguments parse as a JSON array of strings; otherwise shell form."""
    if not args.startswith("["):
        return None
    try:
        val = json.loads(args)
    except json.JSONDecodeError:
        return None
    return val if isinstance(val, list) and all(isinstance(v, str) for v in val) else None


def parse_kv(args: str) -> dict[str, str]:
    """Parse ENV/ARG ``k=v k2="v 2"`` or legacy ``ENV k v`` forms."""
    tokens = shlex.split(args)
    if tokens and "=" not in tokens[0]:
        return {tokens[0]: " ".join(tokens[1:])}
    out: dict[str, str] = {}
    for tok in tokens:
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def substitute(value: str, scope: dict[str, str]) -> str:
    """Docker-style ``$VAR``, ``${VAR}``, ``${VAR:-default}``, ``${VAR:+alt}``; unknown stay."""
    def sub(m: re.Match) -> str:
        name = m.group(1) or m.group(4)
        op, word = m.group(2), m.group(3)
        val = scope.get(name)
        if op == ":-":
            return val if val else substitute(word, scope)
        if op == ":+":
            return substitute(word, scope) if val else ""
        return val if val is not None else m.group(0)
    return re.sub(r"\$\{(\w+)(?:(:[-+])([^}]*))?\}|\$(\w+)", sub, value)


def _stages(instrs: list[_Instr]) -> list[tuple[str, str | None, list[_Instr]]]:
    """Split into stages: (base image or parent stage, stage name, instructions)."""
    stages: list[tuple[str, str | None, list[_Instr]]] = []
    for ins in instrs:
        if ins.op == "FROM":
            toks = [t for t in ins.args.split() if not t.startswith("--")]
            name = toks[2].lower() if len(toks) >= 3 and toks[1].upper() == "AS" else None
            stages.append((toks[0], name, []))
        elif stages:
            stages[-1][2].append(ins)
    return stages


def final_stage(instrs: list[_Instr]) -> tuple[str, list[_Instr]]:
    """External base and root-first instructions inherited by the final stage."""
    stages = _stages(instrs)
    by_name = {name: (base, body) for base, name, body in stages if name}
    base, _, body = stages[-1]
    chain = [body]
    seen: set[str] = set()
    while base.lower() in by_name and base.lower() not in seen:
        seen.add(base.lower())
        base, body = by_name[base.lower()]
        chain.append(body)
    return base, [ins for stage in reversed(chain) for ins in stage]
