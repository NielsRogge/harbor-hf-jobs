# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.60", "huggingface_hub>=0.34"]
# ///
"""Evaluate a model served by HF Inference Providers on AA-Omniscience-Public v1.1 or on a fixed
300-task subset of AutomationBench v1.0.6. No GPU and no sandbox: see evals/api/README.md.

    uv run evals/api/run.py aa-omniscience --model zai-org/GLM-5.4 --provider baseten --effort max --attempts 3

Results are uploaded every few minutes to a private OpenEvals dataset and read back at the start,
so a restarted job continues where the last one stopped.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROUTER = "https://router.huggingface.co/v1"
OMNI = ("ArtificialAnalysis/AA-Omniscience-Public-v1.1", "1f9cbcec472000b28f9782205f1ef9498b45bd21")
AUTOBENCH_REPO, AUTOBENCH_REV = "https://github.com/zapier/AutomationBench.git", "6d210543b7a046f0f451c828cd2dadef774276eb"
AUTOBENCH_DOMAINS = ["finance", "hr", "marketing", "operations", "sales", "support"]
PER_DOMAIN = 50  # of 100 tasks: 300 in total
REPOS = {"aa-omniscience": "OpenEvals/aa-omniscience-results", "automationbench": "OpenEvals/automationbench-results"}

def client():
    from openai import OpenAI

    bill = os.environ.get("HF_BILL_TO")
    return OpenAI(base_url=ROUTER, api_key=os.environ["HF_TOKEN"], max_retries=0,
                  default_headers={"X-HF-Bill-To": bill} if bill else None)


# ------------------------------------------------------------------ questions

def load() -> tuple[list[dict], str]:
    """The questions, and the grader template from the dataset card."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(OMNI[0], "AA-Omniscience_dataset_public.csv", repo_type="dataset", revision=OMNI[1])
    card = Path(hf_hub_download(OMNI[0], "README.md", repo_type="dataset", revision=OMNI[1])).read_text()
    blocks = dict(re.findall(r'(OMNISCIENCE_\w+) = """\n(.*?)"""', card, re.S))
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{**r, "id": str(r["question_id"]),
                 "system": blocks["OMNISCIENCE_ANSWER_PROMPT"].format(domain=r["domain"], subtopic=r["subtopic"])}
                for r in csv.DictReader(f)]
    return rows, blocks["OMNISCIENCE_GRADER_TEMPLATE"].strip()


# ----------------------------------------------------------------- model calls

def ask(cl, args, msgs) -> dict:
    """One streamed completion (long reasoning outlives a gateway's limit on silent connections)."""
    body = {"reasoning_effort": args.effort} if args.effort else {}
    t0, text, n_reason, finish, usage = time.time(), [], 0, None, None
    stream = cl.chat.completions.create(model=args.model_id, messages=msgs, max_tokens=args.max_tokens, stream=True,
                                        stream_options={"include_usage": True}, extra_body=body, timeout=600)
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage.model_dump()
        for c in chunk.choices:
            text.append(c.delta.content or "")
            extra = c.delta.model_extra or {}
            n_reason += len(extra.get("reasoning_content") or extra.get("reasoning") or "")
            finish = c.finish_reason or finish
        if time.time() - t0 > args.max_seconds:
            raise TimeoutError(f"no complete answer after {args.max_seconds} s")
    if not finish:
        raise ConnectionError("stream ended without a finish_reason")
    answer = "".join(text)
    if "</think>" in answer:
        answer = answer.split("</think>")[-1]
    if not answer.strip() and finish != "length":
        raise ValueError(f"empty answer (finish_reason {finish})")
    return {"response": answer.strip(), "reasoning_chars": n_reason, "finish_reason": finish, "usage": usage,
            "seconds": round(time.time() - t0, 1)}


def judge(cl, args, template: str, q: dict, response: str) -> dict:
    if not response:
        return {"grade": "D"}
    prompt = template.format(question=q["question"], target=q["answer"], predicted_answer=response)
    r = cl.chat.completions.create(model=args.judge, messages=[{"role": "user", "content": prompt}], max_tokens=16384,
                                   extra_body={"reasoning_effort": "medium"}, timeout=300)
    out = (r.choices[0].message.content or "").strip()
    m = re.fullmatch(r"\W*([ABCD])\b.*", out, re.S)
    grade = m.group(1) if m else None
    if not grade:
        raise ValueError(f"unreadable grade: {out[-200:]!r}")
    return {"grade": grade, "judge_tokens": r.usage.completion_tokens if r.usage else None}


def retry(fn, tries: int, label: str):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            fatal = getattr(e, "status_code", None) in (400, 401, 402, 403, 404, 422)
            print(f"retry {i + 1}/{tries} {label}: {err}", flush=True)
            if fatal and i >= 1:
                break
            time.sleep(min(90, 3 * 2 ** i))
    return {"error": err}


# ------------------------------------------------------------- result storage

class Store:
    """A local folder mirrored to <repo>/<run>/ in a private dataset."""

    def __init__(self, repo: str, run: str, upload: bool):
        from huggingface_hub import HfApi, snapshot_download

        self.api, self.repo, self.run, self.upload = HfApi(), repo, run, upload
        self.dir = Path("api-results") / run
        self.dir.mkdir(parents=True, exist_ok=True)
        if upload:
            assert repo.startswith("OpenEvals/"), repo
            self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
            if not self.api.dataset_info(repo).private:
                raise SystemExit(f"{repo} is public: refusing to upload benchmark results to it")
            snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{run}/*"], local_dir="api-results")

    def push(self, message: str) -> None:
        if not self.upload:
            return
        for i in range(6):
            try:
                self.api.upload_folder(repo_id=self.repo, repo_type="dataset", folder_path=self.dir, path_in_repo=self.run,
                                       commit_message=f"{self.run}: {message}")
                return
            except Exception as e:  # noqa: BLE001 - the other jobs of this benchmark commit here too
                print(f"upload failed ({type(e).__name__}: {str(e)[:200]})", flush=True)
                time.sleep(20 * (i + 1))
        print("upload given up for now", flush=True)


def wilson(p: float, n: int) -> list[float]:
    z = 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (mid - half) / (1 + z * z / n), 1), round(100 * (mid + half) / (1 + z * z / n), 1)]


def summarize(qs: list[dict], recs: dict[str, dict]) -> dict:
    rows = [recs[q["id"]] for q in qs if "grade" in recs.get(q["id"], {})]
    n, c = len(rows), {g: sum(r["grade"] == g for r in rows) for g in "ABCD"}
    out = {"questions": len(qs), "graded": n, "missing": len(qs) - n, "truncated": sum(r["finish_reason"] == "length" for r in rows),
           "output_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows)}
    if n:
        out.update(index=round(100 * (c["A"] - c["B"]) / n, 1), accuracy=round(100 * c["A"] / n, 1),
                   hallucination_rate=round(100 * c["B"] / (n - c["A"]), 1) if n > c["A"] else 0.0,
                   correct=c["A"], incorrect=c["B"], partial=c["C"], not_attempted=c["D"])
    return out


def progress(done: int, scored: int, errored: int, mean) -> None:
    """The line OpenEvals/eval-jobs-monitor reads."""
    print(f"PROGRESS finished={done} scored={scored} errored={errored} mean={mean}", flush=True)


# ------------------------------------------------------------------ benchmarks

def run_omniscience(args, meta: dict) -> int:
    qs, template = load()
    if args.limit:
        qs = qs[:: max(1, len(qs) // args.limit)][: args.limit]
    print(f"Tasks: {len(qs)} in {OMNI[0]}", flush=True)
    cl, missing, right, seen = client(), 0, 0, 0
    for attempt in range(1, args.attempts + 1):
        st = Store(args.repo, f"{args.run}/attempt-{attempt}", not args.no_upload)
        path = st.dir / "answers.jsonl"
        recs = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if "grade" in r} if path.exists() else {}
        todo = [q for q in qs if q["id"] not in recs]
        print(f"attempt {attempt}: {len(recs)} done, {len(todo)} to go", flush=True)
        lock, last = threading.Lock(), time.time()

        def one(q):
            r = retry(lambda: ask(cl, args, [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["question"]}]), args.tries, q["id"])
            if "error" not in r:
                g = retry(lambda: judge(cl, args, template, q, r["response"]), 8, f"judge {q['id']}")
                r = {**r, **({"judge_error": g["error"]} if "error" in g else g)}
            return {"id": q["id"], **r}  # no question or gold answer

        def save(message):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values()))
            s = {**meta, "attempt": attempt, **summarize(qs, recs)}
            (st.dir / "summary.json").write_text(json.dumps(s, indent=1))
            st.push(message)
            return s

        with ThreadPoolExecutor(args.concurrency) as pool:
            for i, fut in enumerate(as_completed([pool.submit(one, q) for q in todo]), 1):
                r = fut.result()
                with lock:
                    recs[r["id"]] = r
                if i % 10 == 0 or i == len(todo):
                    s = summarize(qs, recs)
                    ok, scored = right + s.get("correct", 0), seen + s["graded"]
                    progress(seen + len(recs), scored, seen + len(recs) - scored, round(ok / scored, 4) if scored else None)
                if time.time() - last > args.save_seconds:
                    save(f"{len(recs)}/{len(qs)} answers")
                    last = time.time()
        s = save("finished")
        missing, right, seen = missing + s["missing"], right + s.get("correct", 0), seen + len(qs)
        print("SUMMARY " + json.dumps(s), flush=True)
    return missing


LIST_TASKS = """
import json, sys
from automationbench.domains import get_combined_dataset
info = lambda r: json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]
print(json.dumps({d: [info(r)["task_name"] for r in get_combined_dataset([d])] for d in sys.argv[1:]}))
"""


def run_automationbench(args, meta: dict) -> int:
    src = Path("AutomationBench").resolve()
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if not src.exists():
        subprocess.run(["git", "clone", "-q", AUTOBENCH_REPO, str(src)], check=True)
        subprocess.run(["git", "-C", str(src), "checkout", "-q", AUTOBENCH_REV], check=True)
        subprocess.run(["uv", "sync", "-q", "--frozen"], cwd=src, env=env, check=True)
    st = Store(args.repo, f"{args.run}/attempt-1", not args.no_upload)
    names = json.loads(subprocess.run(
        ["uv", "run", "--frozen", "python", "-c", LIST_TASKS, *AUTOBENCH_DOMAINS], cwd=src, env=env, check=True,
        capture_output=True, text=True).stdout.splitlines()[-1])
    # The fixed subset: the 50 tasks of each domain whose names have the lowest SHA-256.
    subset = {d: sorted(n, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[: args.limit or PER_DOMAIN] for d, n in names.items()}
    digest = hashlib.sha256(json.dumps(subset, sort_keys=True).encode()).hexdigest()[:12]
    total = sum(map(len, subset.values()))
    print(f"Tasks: {total} in subset {digest}", flush=True)
    per_domain = max(1, args.concurrency // len(AUTOBENCH_DOMAINS))

    def run_domain(dom: str) -> list[dict] | None:
        slim, raw = st.dir / f"{dom}.json", src / f"{dom}.json"
        if slim.exists():
            return json.loads(slim.read_text())
        cmd = ["uv", "run", "--frozen", "auto-bench", "--model", args.model_id, "--base-url", ROUTER, "--api", "chat_completions",
               "--api-key-var", "HF_TOKEN", "--toolset", "api", "--domains", dom, "--tasks", ",".join(subset[dom]),
               "--export-json", str(raw), "--max-concurrent", str(per_domain),
               "--extra-body", json.dumps({"max_tokens": args.max_tokens})]
        if os.environ.get("HF_BILL_TO"):
            cmd += ["--headers", f"X-HF-Bill-To={os.environ['HF_BILL_TO']}"]
        if args.effort:
            cmd += ["--reasoning-effort", args.effort]
        code = subprocess.run(cmd, cwd=src, env=env).returncode
        data = json.loads(raw.read_text()) if raw.exists() else {"tasks": []}
        if len(data["tasks"]) != len(subset[dom]):  # auto-bench also exports partial results
            print(f"{dom}: auto-bench exited {code} with {len(data['tasks'])}/{len(subset[dom])} tasks", flush=True)
            return None
        keep = ("id", "name", "score", "passed", "steps", "num_tool_calls", "input_tokens", "cached_input_tokens",
                "output_tokens", "model_time_s", "stop_reasons", "died_on_refusal")
        with gzip.open(st.dir / f"{dom}-full.json.gz", "wt") as f:
            json.dump(data, f)
        slim.write_text(json.dumps([{k: t.get(k) for k in keep} for t in data["tasks"]]))
        return json.loads(slim.read_text())

    results: dict[str, list[dict]] = {}
    pool = ThreadPoolExecutor(len(AUTOBENCH_DOMAINS))
    futures = {pool.submit(run_domain, d): d for d in AUTOBENCH_DOMAINS}
    for fut in as_completed(futures):
        dom, res = futures[fut], fut.result()
        if res is None:
            continue
        results[dom] = res
        tasks = [t for r in results.values() for t in r]
        # A rollout that did not end with a model stop was cut off by an API error, a length limit or the step cap.
        cut = sum((t.get("stop_reasons") or ["none"])[-1] != "stop" for t in tasks)
        p = sum(bool(t["passed"]) for t in tasks) / len(tasks)
        s = {**meta, "subset": digest, "tasks": len(tasks), "tasks_expected": total, "pass_rate": round(100 * p, 1), "ci95": wilson(p, len(tasks)),
             "partial_credit": round(100 * sum(t["score"] or 0 for t in tasks) / len(tasks), 1), "ended_without_stop": cut,
             "by_domain": {d: round(100 * sum(bool(t["passed"]) for t in r) / len(r), 1) for d, r in results.items()},
             **{k: sum(t.get(k) or 0 for t in tasks) for k in ("input_tokens", "cached_input_tokens", "output_tokens")}}
        (st.dir / "summary.json").write_text(json.dumps(s, indent=1))
        st.push(f"{dom} done")
        progress(len(tasks), len(tasks), 0, round(p, 4))
        print("SUMMARY " + json.dumps(s), flush=True)
    return total - sum(map(len, results.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bench", choices=REPOS)
    p.add_argument("--model", required=True)
    p.add_argument("--provider", required=True, help="pinned, so that a run is one deployment of the model")
    p.add_argument("--effort", help="reasoning_effort")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=131072)
    p.add_argument("--max-seconds", type=int, default=7200, help="per answer")
    p.add_argument("--tries", type=int, default=8)
    p.add_argument("--judge", default="openai/gpt-oss-120b:cerebras")
    p.add_argument("--save-seconds", type=int, default=600)
    p.add_argument("--limit", type=int, help="smoke test: this many questions (AutomationBench: per domain)")
    p.add_argument("--no-upload", action="store_true")
    args = p.parse_args()
    args.repo, args.model_id = REPOS[args.bench], f"{args.model}:{args.provider}"
    args.run = f"{args.model.split('/')[-1]}__{args.provider}__{args.effort or 'default'}" + (f"__limit{args.limit}" if args.limit else "")
    meta = {"benchmark": args.bench, "model": args.model, "provider": args.provider, "effort": args.effort,
            "revision": OMNI[1] if args.bench == "aa-omniscience" else AUTOBENCH_REV, "max_tokens": args.max_tokens}
    if args.bench != "automationbench":
        meta.update(judge=args.judge)
    missing = (run_automationbench if args.bench == "automationbench" else run_omniscience)(args, meta)
    if missing:
        sys.exit(f"{missing} missing: start the same job again to fill them in")


if __name__ == "__main__":
    main()
