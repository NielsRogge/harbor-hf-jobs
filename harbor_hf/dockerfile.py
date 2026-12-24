"""Dockerfile parsing and prebuilt "prefix" images (no Harbor dependency).

A prefix image is the result of a single-stage Dockerfile's instructions up to, not including,
its first COPY/ADD: the base image plus the package installs, i.e. the slow part of a replay,
and nothing from the build context. LHTB's separate verifiers COPY the hidden tests into the
image, so the full image must stay private, but the prefix carries no test material and can be
public. The backend starts from the prefix image (when HF_JOBS_PREFIX_IMAGE_TEMPLATE is set),
applies the prefix's ENV/ARG/WORKDIR/USER to its state without re-running its RUNs, and replays
the rest. The tag carries a hash of the prefix's instructions, so a changed Dockerfile never
matches a stale image (it falls back to a full replay).

    python -m harbor_hf.dockerfile TASK_DIR [TASK_DIR ...]   # print tag + prefix Dockerfile
"""

from __future__ import annotations

import hashlib
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


def task_image_context(environment_dir: Path) -> Path | None:
    """For a `verifier_image = "task"` grader: the task's environment/ to build from.

    Harbor hands the verifier environment the task's tests/ dir. When that has no
    Dockerfile and the task declares `verifier_image = "task"`, the grader image is
    the task's own image plus tests/ at /tests (as the PLE kit builds it:
    `FROM <task image>` + `COPY . /tests`).
    """
    if (environment_dir / "Dockerfile").exists():
        return None
    task_dir = environment_dir.parent
    env_dir = task_dir / "environment"
    try:
        meta = tomllib.loads((task_dir / "task.toml").read_text()).get("metadata", {})
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if meta.get("verifier_image") == "task" and (env_dir / "Dockerfile").exists():
        return env_dir
    return None


def build_context(environment_dir: Path) -> Path:
    return task_image_context(environment_dir) or environment_dir


@dataclass
class _Instr:
    op: str
    args: str


_HEREDOC = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")


def _parse_dockerfile(text: str) -> list[_Instr]:
    """Split a Dockerfile into instructions (joins continuations, drops comments).

    A heredoc body (``RUN python - <<'EOF' ... EOF``) stays part of its instruction, joined
    with newlines, so its lines (e.g. ``from x import y``) are never read as instructions.
    """
    instrs: list[_Instr] = []
    buf = ""
    lines = iter(text.splitlines())
    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            continue  # comment lines inside a continuation are ignored by Docker
        if line.endswith("\\"):
            # Docker drops the backslash-newline and adds nothing: `python -c "\` followed by an
            # unindented line must not become `python -c " import ...` (IndentationError).
            buf += line[:-1]
            continue
        buf += line
        for m in _HEREDOC.finditer(line):
            for body in lines:
                buf += "\n" + body
                if (body.lstrip("\t") if m.group(1) else body) == m.group(3):
                    break
        op, _, rest = buf.strip().partition(" ")
        instrs.append(_Instr(op.upper(), rest.strip()))
        buf = ""
    if buf.strip():
        op, _, rest = buf.strip().partition(" ")
        instrs.append(_Instr(op.upper(), rest.strip()))
    return instrs


# Instructions whose effect lives only in image metadata / our replay state.
_STATE_OPS = {"ARG", "ENV", "WORKDIR", "USER", "LABEL", "EXPOSE", "CMD", "ENTRYPOINT",
              "HEALTHCHECK", "STOPSIGNAL", "VOLUME", "MAINTAINER"}


def split_prefix(instrs: list[_Instr]) -> tuple[list[_Instr], list[_Instr]] | None:
    """(prefix, rest) for a single-stage Dockerfile whose prefix has at least one RUN; else None.

    prefix = everything before the first COPY/ADD (incl. pre-FROM ARGs and the FROM).
    """
    if sum(i.op == "FROM" for i in instrs) != 1 or not instrs or instrs[0].op not in ("FROM", "ARG"):
        return None
    cut = next((k for k, i in enumerate(instrs) if i.op in ("COPY", "ADD")), len(instrs))
    prefix, rest = instrs[:cut], instrs[cut:]
    if not any(i.op == "RUN" for i in prefix):
        return None  # nothing slow to skip
    if any(i.op not in _STATE_OPS | {"FROM", "RUN"} for i in prefix):
        return None
    return prefix, rest


def prefix_text(prefix: list[_Instr]) -> str:
    return "".join(f"{i.op} {i.args}\n" for i in prefix)


def prefix_hash(prefix: list[_Instr]) -> str:
    return hashlib.sha256(prefix_text(prefix).encode()).hexdigest()[:12]


def prefix_image(template: str, task: str, prefix: list[_Instr]) -> str:
    return (template.replace("{task_lower}", task.lower()).replace("{task}", task)
            .replace("{hash}", prefix_hash(prefix)))


def main() -> None:
    for d in map(Path, sys.argv[1:]):
        for sub in ("tests", "environment"):
            df = d / sub / "Dockerfile"
            if not df.exists():
                continue
            sp = split_prefix(_parse_dockerfile(df.read_text()))
            if sp:
                print(f"### {d.name.lower()} {sub} {prefix_hash(sp[0])}")
                print(prefix_text(sp[0]), end="")


if __name__ == "__main__":
    main()


def has_heredoc(instrs: list[_Instr]) -> bool:
    return any(i.op in ("RUN", "COPY", "ADD") and _HEREDOC.search(i.args.split("\n", 1)[0])
               for i in instrs)


def replayable(instrs: list[_Instr]) -> bool:
    """Single-stage, starts with FROM (or ARGs), and no heredocs: the replay can run it."""
    froms = [i for i in instrs if i.op == "FROM"]
    return len(froms) == 1 and bool(instrs) and instrs[0].op in ("FROM", "ARG") and not has_heredoc(instrs)


def inline_heredocs(text: str) -> str:
    """Rewrite quoted ``RUN ... <<'TAG'`` heredocs for builders without heredoc support (kaniko).

    Kaniko runs ``RUN python - <<'PYEOF'`` with the body dropped (``python -`` reads nothing).
    Each quoted heredoc body is written to a temp file from base64 and the ``<<'TAG'`` becomes
    ``< file``, which is what the shell would do with a quoted (non-expanding) heredoc.
    Unquoted heredocs (which expand ``$VARS``) are refused.
    """
    import base64

    out: list[str] = []
    lines = text.splitlines()
    i = n = 0
    while i < len(lines):
        line = lines[i]
        m = _HEREDOC.search(line)
        if not (m and line.lstrip().upper().startswith("RUN ")):
            out.append(line)
            i += 1
            continue
        if not m.group(2):
            raise ValueError(f"unquoted heredoc (expands variables) not supported: {line.strip()}")
        tag, strip_tabs = m.group(3), bool(m.group(1))
        body: list[str] = []
        i += 1
        while i < len(lines) and (lines[i].lstrip("\t") if strip_tabs else lines[i]) != tag:
            body.append(lines[i].lstrip("\t") if strip_tabs else lines[i])
            i += 1
        i += 1  # the terminator
        path = f"/tmp/.heredoc-{n}"
        n += 1
        data = base64.b64encode(("\n".join(body) + "\n").encode()).decode()
        cmd = line.lstrip()[4:].lstrip()
        cmd = _HEREDOC.sub(f"< {path}", cmd, count=1)
        out.append(f"RUN printf '%s' '{data}' | base64 -d > {path} && {{ {cmd} ; }} && rm -f {path}")
    return "\n".join(out) + "\n"
