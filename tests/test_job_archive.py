"""The code archive jobs get (scripts/job_archive.txt, packed by scripts/launch_job.sh) stays small and complete.

Every job spec carries the archive xz + base64 in CODE_B64_*, and `gpu_queue.py submit` sends it once more,
next to the packed queue (QUEUE_B64, at most 120,000 chars), in one HF Jobs request, which Jobs refuses over
~256 KiB ("request entity too large" at 275 KB, 2026-12-22). On 2026-12-24 a 239,848-char archive no longer
fit, and queues shipped an older commit's code instead. Hence a budget, and checks that the slimmer archive
still holds everything a job imports or runs.

The archive measured here is the one jobs get: scripts/job_archive.py (what launch_job.sh runs) at a commit of the
working tree's tracked files (`git stash create`, else HEAD), so with comments and most docstrings blanked.
"""
import ast
import base64
import io
import lzma
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "scripts" / "job_archive.txt"
# base64 chars of the xz archive. HF Jobs refuses a request over ~256 KiB (262,144 bytes); gpu_queue.py submit
# sends the archive plus the packed queue of the specs still pending or running (30,336 chars for the 342 such
# specs of 37 suites on 2026-12-24) and ~2 KB of command, labels and other env. 200,000 leaves >= 55 KB for
# the queue. Past it, move local-only code out (scripts/job_archive.txt) before adding more to the jobs.
# Comments and docstrings cost nothing since scripts/job_archive.py blanks them (2026-12-26: 198,376 chars as committed,
# 136,384 shipped), so write notes where they help.
BUDGET = 200_000

# Modules the job entry points run (scripts/*.sh `python -m ...`, harbor_hf.run's agents), imported for real.
RUNTIME_MODULES = ["harbor_hf.run", "harbor_hf.pi_agent", "harbor_hf.hf_jobs", "harbor_hf.live",
                   "harbor_hf.upload", "harbor_hf.reasoning_history", "harbor_hf.regrade", "harbor_hf.judge_tasks", "harbor_hf.selftest",
                   "harbor_hf.lhtb_agent", "harbor_hf.mswea_agent", "harbor_hf.lhtb_contamination",
                   "harbor_hf.benchmarks.deep_swe", "harbor_hf.benchmarks.ple", "harbor_hf.benchmarks.lhtb",
                   "harbor_hf.benchmarks.terminal_bench_2_1"]
sys.path.insert(0, str(ROOT / "scripts"))
import job_archive  # noqa: E402

# Imported by gpu_queue.py only for `build` and `list`, which run where the queue is built, never in the controller job
# (it runs `gpu_queue.py run`), so they stay out of the archive.
# scripts/auto_rerun.py: only with AUTO_RERUN=1, and then stage / submit send it to the controller (with grading.py and the
# task lists it reads) in CONTROLLER_FILES, so the job archive stays as it is.
LOCAL_ONLY = {"scripts/queue_build.py", "scripts/queue_suites.py", "scripts/auto_rerun.py"}


def tree_ref() -> str:
    """A commit of the working tree as it is (new files included), made in a scratch index: the tree is untouched."""
    with tempfile.TemporaryDirectory() as d:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(d) / "index"), "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "t@t"}
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()
        git("read-tree", "HEAD")
        git("add", "-A")
        return git("commit-tree", git("write-tree"), "-p", "HEAD", "-m", "working tree")


def build_archive() -> bytes:
    """What launch_job.sh ships for the working tree: scripts/job_archive.py's tar.xz."""
    return job_archive.build(tree_ref(), cache=False)


def members(xz: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(xz))) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def entry_scripts() -> set[str]:
    return set(re.findall(r"ENTRY=(scripts/[\w.-]+)", (ROOT / "scripts" / "launch_job.sh").read_text()))


def code_lines(text: str) -> str:
    return "\n".join(l.split(" #")[0] for l in text.splitlines() if not l.lstrip().startswith("#"))


def references(path: Path) -> set[str]:
    """Modules (dotted) and repo files (paths) a file runs or imports: every import statement at any depth,
    `module:attr` import paths, and in shell scripts and YAML the `-m module` and scripts/... it runs."""
    text = path.read_text()
    found = set(re.findall(r"\b(harbor_hf(?:\.\w+)+):\w+", code_lines(text)))
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                found |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module)
                found |= {f"{node.module}.{a.name}" for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level:
                pkg = ".".join(path.relative_to(ROOT).with_suffix("").parts[:-node.level])
                base = f"{pkg}.{node.module}" if node.module else pkg
                found.add(base)
                found |= {f"{base}.{a.name}" for a in node.names}
    else:
        code = code_lines(text)
        found |= set(re.findall(r"-m (harbor_hf(?:\.\w+)+)", code))
        found |= set(re.findall(r"(scripts/[\w.-]+\.(?:py|sh))\b", code))
    return found


def resolve(ref: str) -> str | None:
    """The repo file a reference names, or None for third-party modules and names that are not modules."""
    if "/" in ref:
        return ref
    for cand in (ref.replace(".", "/") + ".py", ref.replace(".", "/") + "/__init__.py"):
        if (ROOT / cand).is_file():
            return cand
    return None


class TestJobArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xz = build_archive()
        cls.shipped = members(cls.xz)
        cls.files = set(cls.shipped)

    def test_under_budget(self):
        size = len(base64.b64encode(self.xz))
        self.assertLess(size, BUDGET, f"job archive is {size} base64 chars; trim scripts/job_archive.txt")
        self.assertEqual(base64.b64decode(subprocess.run([sys.executable, str(ROOT / "scripts/job_archive.py"), "HEAD"],
                                                         capture_output=True, check=True).stdout),
                         job_archive.build("HEAD"), "the CLI launch_job.sh runs ships something else")

    def test_entry_points_and_helpers_included(self):
        self.assertTrue(entry_scripts(), "no ENTRY=scripts/... found in launch_job.sh")
        for f in entry_scripts() | {"pyproject.toml", "scripts/gpu_queue.py", "evals/api/local.py"}:
            self.assertIn(f, self.files)
        for f in self.files:
            self.assertTrue((ROOT / f).is_file(), f)

    def test_shipped_files_differ_only_in_comments(self):
        """Each shipped file is the repo's, or (.py/.sh/.yaml) the same code on the same lines minus notes."""
        unslimmed = []
        for f, data in self.shipped.items():
            src = (ROOT / f).read_bytes()
            if data == src:
                if f.endswith((".py", ".sh", ".yaml")) and data != job_archive.slim(f, src):
                    unslimmed.append(f)
                continue
            self.assertTrue(f.endswith((".py", ".sh", ".yaml")), f)
            self.assertEqual(len(data.splitlines()), len(src.splitlines()), f"{f}: line numbers moved")
            if f.endswith(".py"):
                compile(data, f, "exec")
        self.assertEqual(unslimmed, [], "these failed their check in scripts/job_archive.py and ship with their notes")

    def test_slimming_rules(self):
        py = ('"""Module doc."""\nimport sys  # why\n# note\n\n\ndef f():\n    """Doc \u2014 long\n    two."""; x = "# kept"\n'
              '    return x\n\n\nclass C:\n    """Kept: classes may be schemas."""\n')
        out = job_archive.slim_python(py)
        self.assertEqual(out, '""\nimport sys\n\n\n\ndef f():\n    """\n        """; x = "# kept"\n    return x\n\n\n'
                              'class C:\n    """Kept: classes may be schemas."""\n')
        self.assertIn("Module doc", job_archive.slim_python('"""Module doc."""\nprint(__doc__)\n'))
        sh = "#!/bin/bash\n# note\ncat <<-'EOF' >x\n\t# content\n\tEOF\n# note\n"
        self.assertEqual(job_archive.slim_shell(sh), "#!/bin/bash\n\ncat <<-'EOF' >x\n\t# content\n\tEOF\n\n")
        sh = "echo '\n# quoted\n'\n"
        self.assertEqual(job_archive.slim("a.sh", sh.encode()), sh.encode())  # bash parses it differently: left as is
        self.assertEqual(job_archive.slim_shell("#!/bin/bash\n  # note\necho hi # tail\n"), "#!/bin/bash\n\necho hi # tail\n")
        self.assertEqual(job_archive.slim_yaml("# a\nk: 1\n"), "\nk: 1\n")
        block = "k: |\n  x\n  # y\n"
        self.assertEqual(job_archive.slim("a.yaml", block.encode()), block.encode())

    def test_everything_jobs_import_or_run_is_included(self):
        roots = entry_scripts() | {"scripts/gpu_queue.py"} | {f for f in self.files
                                                              if f.startswith("harbor_hf/benchmarks/") and f.endswith(".yaml")}
        missing, seen, todo = {}, set(), sorted(roots)
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            for ref in references(ROOT / f):
                target = resolve(ref)
                if target is None or target in seen or target in LOCAL_ONLY or not (ROOT / target).is_file():
                    continue
                if target not in self.files:
                    missing.setdefault(target, f)
                else:
                    todo.append(target)
        self.assertEqual(missing, {}, "used by jobs (file: what uses it) but left out of scripts/job_archive.txt")

    def test_extracted_archive_imports(self):
        """Unpack the archive alone and import the runtime modules from it (needs harbor installed)."""
        try:
            import harbor  # noqa: F401
        except ImportError:
            self.skipTest("harbor is not installed")
        with tempfile.TemporaryDirectory() as d:
            with tarfile.open(fileobj=io.BytesIO(lzma.decompress(self.xz))) as tar:
                tar.extractall(d, filter="data")
            code = ("import importlib, sys; sys.path.insert(0, sys.argv[1]); "
                    "[importlib.import_module(m) for m in sys.argv[2:]]; "
                    "bad = [m.__name__ for m in list(sys.modules.values()) if m.__name__.startswith('harbor_hf') "
                    "and getattr(m, '__file__', None) and not m.__file__.startswith(sys.argv[1])]; "
                    "assert not bad, bad")
            r = subprocess.run([sys.executable, "-c", code, d, *RUNTIME_MODULES], cwd=d, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            # The queue controller job runs `gpu_queue.py run` from the archive: the module must import from it alone,
            # without the suite catalog (scripts/queue_suites.py, LOCAL_ONLY).
            code = ("import sys; sys.path.insert(0, 'scripts'); import gpu_queue as q; "
                    "assert callable(q.cycle) and callable(q.load), 'controller entry points missing'; "
                    "bad = [m for m in sys.modules if m.startswith(('scripts.queue_', 'harbor_hf'))]; assert not bad, bad")
            r = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            # Entry points run from the archive, with the same usage text as the repo's (module docstrings kept).
            for cmd in (["-m", "harbor_hf.run", "--help"], ["evals/api/ab_pi.py", "--help"], ["scripts/gpu_queue.py", "help"]):
                got = subprocess.run([sys.executable, *cmd], cwd=d, capture_output=True, text=True)
                want = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual((got.returncode, got.stdout, got.stderr.replace(d, "<root>")),
                                 (want.returncode, want.stdout, want.stderr.replace(str(ROOT), "<root>")), cmd)
            code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('local', 'evals/api/local.py'); "
                    "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); assert callable(m.main)")
            r = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            for f in sorted(x for x in self.files if x.endswith(".sh")):
                r = subprocess.run(["bash", "-n", f], cwd=d, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"{f}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
