"""Build the code archive HF Jobs get: the files of scripts/job_archive.txt at a commit, without their comments.

    python scripts/job_archive.py [REF]          # base64 of the tar.xz, on one line (scripts/launch_job.sh)
    python scripts/job_archive.py --stats [REF]  # sizes before and after slimming

Every job carries this archive (CODE_B64_*), and `gpu_queue.py submit` sends it with the packed queue in one request,
which HF Jobs refuses over ~256 KiB (tests/test_job_archive.py checks the budget). The comments and docstrings that
explain the code stay in the repo; jobs get a copy without them, so that notes don't count against the budget:

- Python: comments, and the docstrings of functions and methods and of modules that don't read their own __doc__
  (argparse descriptions, usage messages) become blank. Class docstrings stay. A file is slimmed only if its syntax
  tree is unchanged apart from those docstrings, every node on the same line and column, so tracebacks still point
  at the right line of the repo's file.
- Shell: whole-line comments outside heredocs (not the #! line) become blank lines, only if `declare -f` prints the same parsed script
  before and after, so heredocs and quoted strings are untouched.
- YAML: whole-line comments become blank lines, only if the file loads to the same data.

Anything else (the .ts tool, chat templates, JSON, TOML, Markdown) ships as committed, and a file that fails its check
ships unchanged. The tar is the commit's own `git archive` (same paths, modes and pax header), so jobs unpack it with
`base64 -d | tar -xJ` as before. Builds are cached per commit and builder in $TMPDIR/harbor-job-archive.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import lzma
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tokenize
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LIST = "scripts/job_archive.txt"


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


def pathspecs(ref: str) -> list[str]:
    """scripts/job_archive.txt at REF (the working tree's for an older commit without one)."""
    try:
        text = _git("show", f"{ref}:{LIST}").decode()
    except subprocess.CalledProcessError:
        text = (ROOT / LIST).read_text()
    return [l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]


# --- Python -------------------------------------------------------------------------------------------------------

def _docstring(body: list[ast.stmt]) -> ast.Expr | None:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[0]
    return None


def _docstrings(tree: ast.Module, keep_module: bool) -> list[ast.Expr]:
    found = [] if keep_module else [_docstring(tree.body)]
    found += [_docstring(n.body) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return [d for d in found if d is not None]


def _shape(tree: ast.Module, docs: set[tuple[int, int]]) -> list:
    """Every node's type, position and (docstrings aside) content; docs holds where docstrings start."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and (n.lineno, n.col_offset) in docs and isinstance(n.value, str):
            out.append(("doc", n.lineno, n.col_offset))
            continue
        fields = {k: v for k, v in ast.iter_fields(n)
                  if not isinstance(v, ast.AST) and not (isinstance(v, list) and any(isinstance(x, ast.AST) for x in v))}
        out.append((type(n).__name__, getattr(n, "lineno", None), getattr(n, "col_offset", None), sorted(fields.items())))
    return out


def slim_python(src: str) -> str:
    keep_module = "__doc__" in src
    tree = ast.parse(src)
    # ast offsets count UTF-8 bytes. Docstrings first (by position in the original), then comments (by token position).
    lines = [l.encode() for l in src.splitlines(keepends=True)]
    for d in _docstrings(tree, keep_module):
        first, last = d.lineno - 1, d.end_lineno - 1
        rest = lines[last][d.end_col_offset:]
        # Code after the docstring on its last line (`"""...""" ; x = 1`) keeps its column: pad with spaces.
        pad = (d.end_col_offset - (d.col_offset if first == last else 0)) if rest.strip() else 0
        if first == last:
            lines[first] = lines[first][:d.col_offset] + b'"' + b" " * max(pad - 2, 0) + b'"' + rest
        else:
            lines[first] = lines[first][:d.col_offset] + b'"""\n'
            for i in range(first + 1, last):
                lines[i] = b"\n"
            lines[last] = b" " * max(pad - 3, 0) + b'"""' + rest
    text = b"".join(lines).decode()
    lines = text.splitlines(keepends=True)
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT and not (tok.start[0] == 1 and tok.string.startswith("#!")):
            row, col = tok.start
            line = lines[row - 1]
            lines[row - 1] = line[:col].rstrip() + ("\n" if line.endswith("\n") else "")
    out = "".join(lines)
    new = ast.parse(out)
    docs = {(d.lineno, d.col_offset) for d in _docstrings(tree, keep_module)}
    if _shape(tree, docs) != _shape(new, docs) or len(out.splitlines()) != len(src.splitlines()):
        raise ValueError("syntax tree changed")
    return out


# --- Shell and YAML -----------------------------------------------------------------------------------------------

_COMMENT_LINE = re.compile(r"^[ \t]*#(?!!)")


def _blank_comment_lines(src: str) -> str:
    return "".join("\n" if _COMMENT_LINE.match(l) and not (i == 0 and l.startswith("#!")) else l
                   for i, l in enumerate(src.splitlines(keepends=True)))


def _bash_parsed(src: str) -> str:
    """The script as bash parses it, comments dropped: the body of a function wrapping it, printed by declare -f."""
    with tempfile.NamedTemporaryFile("w", suffix=".sh") as f:
        f.write(f"__job_archive_check() {{\n{src}\n}}\ndeclare -f __job_archive_check\n")
        f.flush()
        r = subprocess.run(["bash", "--norc", "--noprofile", f.name], capture_output=True, text=True,
                           env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    if r.returncode:
        raise ValueError(f"bash could not parse it: {r.stderr[-300:]}")
    return r.stdout


_HEREDOC = re.compile(r"(?<!<)<<(-?)[ \t]*(['\"]?)(\w+)\2")


def _blank_shell_comments(src: str) -> str:
    """Whole-line comments outside heredocs (their lines are the heredoc's content) become blank lines."""
    out, ends = [], []
    for i, line in enumerate(src.splitlines(keepends=True)):
        if ends:
            if line.rstrip("\n").lstrip("\t" if ends[0][0] else "") == ends[0][1]:
                ends.pop(0)
            out.append(line)
            continue
        out.append("\n" if _COMMENT_LINE.match(line) and not (i == 0 and line.startswith("#!")) else line)
        ends += [(bool(m.group(1)), m.group(3)) for m in _HEREDOC.finditer(line)]
    return "".join(out)


def slim_shell(src: str) -> str:
    out = _blank_shell_comments(src)
    if _bash_parsed(out) != _bash_parsed(src):
        raise ValueError("bash parses it differently")
    return out


def slim_yaml(src: str) -> str:
    out = _blank_comment_lines(src)
    if yaml.safe_load(out) != yaml.safe_load(src):
        raise ValueError("loads to different data")
    return out


SLIMMERS = {".py": slim_python, ".sh": slim_shell, ".yaml": slim_yaml, ".yml": slim_yaml}


def slim(name: str, data: bytes) -> bytes:
    fn = SLIMMERS.get(Path(name).suffix)
    if fn is None:
        return data
    try:
        return fn(data.decode()).encode()
    except (ValueError, SyntaxError, UnicodeDecodeError, tokenize.TokenError, yaml.YAMLError) as e:
        print(f"job_archive: {name} ships unslimmed ({e})", file=sys.stderr)
        return data


# --- The archive --------------------------------------------------------------------------------------------------

def slim_tar(tar_bytes: bytes) -> bytes:
    """The same tar (members, modes, mtimes, pax header) with slimmed file contents."""
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as src, \
            tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT, pax_headers=src.pax_headers) as dst:
        for m in src.getmembers():
            if m.isfile():
                data = slim(m.name, src.extractfile(m).read())
                m.size = len(data)
                dst.addfile(m, io.BytesIO(data))
            else:
                dst.addfile(m)
    return out.getvalue()


def git_tar(ref: str) -> bytes:
    return _git("archive", "--format=tar", ref, "--", *pathspecs(ref))


def build(ref: str = "HEAD", cache: bool = True) -> bytes:
    """tar.xz of the slimmed archive at REF, cached per commit and builder version."""
    commit = _git("rev-parse", f"{ref}^{{commit}}").decode().strip()
    me = hashlib.sha256(Path(__file__).read_bytes() + yaml.__version__.encode()).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / "harbor-job-archive" / f"{commit}-{me}-{sys.version_info[0]}.{sys.version_info[1]}.tar.xz"
    if cache and path.exists():
        return path.read_bytes()
    xz = lzma.compress(slim_tar(git_tar(commit)), preset=9 | lzma.PRESET_EXTREME)
    if not cache:
        return xz
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(xz)
    tmp.replace(path)
    return xz


def main() -> None:
    args = sys.argv[1:]
    stats = "--stats" in args
    args = [a for a in args if a != "--stats"]
    ref = args[0] if args else "HEAD"
    if stats:
        raw = git_tar(ref)
        before = len(base64.b64encode(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)))
        print(f"{ref}: {before} base64 chars as committed, {len(base64.b64encode(build(ref)))} slimmed")
        return
    sys.stdout.write(base64.b64encode(build(ref)).decode())


if __name__ == "__main__":
    main()
