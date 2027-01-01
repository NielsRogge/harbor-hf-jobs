# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.60", "huggingface_hub>=0.34", "pillow"]
# ///
"""Evaluate a vision model on moonshotai/PerceptionBench (3,000 questions) through HF Inference Providers, or any
OpenAI-compatible server with --base-url. Follows Moonshot's eval/eval.py: same messages, token limit and judge prompt.

    uv run evals/perceptionbench/run.py --model Qwen/Qwen4-35B-A3B --provider primeintellect --effort xhigh

Questions run in one fixed order in which every prefix is balanced over the 10 skills and the two sources, so --limit 1000
is a subset of the full run. Results go to a private OpenEvals dataset; a restarted job continues from them.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROUTER = "https://router.huggingface.co/v1"
DATASET, DATASET_REV = "moonshotai/PerceptionBench", "6ba8c3135c7675ad6a5c141536a86b9460c70960"
REPO = "OpenEvals/perceptionbench-results"
JUDGE_PROMPT_URL = ("https://raw.githubusercontent.com/MoonshotAI/PerceptionBench/"
                    "ba032c06e9b6ee3679171ff6ba643b7a0cfebe2e/eval/judge_prompt.txt")
JUDGE_PROMPT_SHA256 = "3736ab84d90d96a0344a25bf96a1d9ac2a0672656bbc1eeb01176f20cd3d6397"
IMAGE = re.compile(r"<\|image_(\d+)\|>")


def client(base_url: str):
    from openai import OpenAI

    bill = os.environ.get("HF_BILL_TO") if base_url == ROUTER else None
    return OpenAI(base_url=base_url, api_key=os.environ["HF_TOKEN"] if base_url == ROUTER else "none", max_retries=0,
                  default_headers={"X-HF-Bill-To": bill} if bill else None)


# ------------------------------------------------------------------ questions

def load() -> tuple[Path, list[dict]]:
    """The dataset file (1.6 GB, images inline) and, per question, its metadata and position in the file."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(DATASET, "PerceptionBench.jsonl", repo_type="dataset", revision=DATASET_REV))
    qs, pos = [], 0
    with open(path, "rb") as f:
        for line in f:
            r = json.loads(line)
            qs.append({"id": str(r["index"]), "skill": r["error_category"], "derived": r["source_bmk"] != "NA", "pos": pos})
            pos += len(line)
    strata = defaultdict(list)
    for q in qs:
        strata[q["skill"], q["derived"]].append(q)
    order = []
    for key in sorted(strata):
        s = sorted(strata[key], key=lambda q: hashlib.sha256(q["id"].encode()).hexdigest())
        order += [((i + 0.5) / len(s), key, q) for i, q in enumerate(s)]
    return path, [q for *_, q in sorted(order, key=lambda t: t[:2])]


def read(path: Path, q: dict) -> dict:
    with open(path, "rb") as f:
        f.seek(q["pos"])
        return json.loads(f.readline())


def as_png(url: str) -> str:
    """llama.cpp does not decode WebP (6 of the images): the same pixels as PNG."""
    from PIL import Image

    raw = base64.b64decode(url.split(",", 1)[1])
    if raw[8:12] != b"WEBP":
        return url
    out = io.BytesIO()
    Image.open(io.BytesIO(raw)).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def messages(rec: dict, png: bool = False) -> list[dict]:
    """build_messages of Moonshot's evaluator: text and images interleaved, unreferenced images last."""
    images, problem = rec.get("image") or [], rec["problem"] or ""
    if png:
        images = [as_png(im) for im in images]
    content, last, used = [], 0, set()
    for m in IMAGE.finditer(problem):
        n = int(m.group(1))
        if 1 <= n <= len(images):
            used.add(n - 1)
            if problem[last:m.start()]:
                content.append({"type": "text", "text": problem[last:m.start()]})
            content.append({"type": "image_url", "image_url": {"url": images[n - 1]}})
            last = m.end()
    if problem[last:]:
        content.append({"type": "text", "text": problem[last:]})
    content += [{"type": "image_url", "image_url": {"url": im}} for k, im in enumerate(images) if k not in used]
    return [{"role": "user", "content": content}]


# ----------------------------------------------------------------- model calls

def ask(cl, args, msgs) -> dict:
    """One streamed completion (long reasoning outlives a gateway's limit on silent connections)."""
    t0, text, n_reason, finish, usage = time.time(), [], 0, None, None
    stream = cl.chat.completions.create(
        model=args.model_id, messages=msgs, max_tokens=args.max_tokens, stream=True, stream_options={"include_usage": True},
        extra_body={"reasoning_effort": args.effort} if args.effort else {}, timeout=600)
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
    if not finish or finish == "error":
        raise ConnectionError(f"stream ended with finish_reason {finish}")
    answer = "".join(text)
    if "</think>" in answer:
        answer = answer.split("</think>")[-1]
    if not answer.strip() and finish != "length":
        raise ValueError(f"empty answer (finish_reason {finish})")
    return {"response": answer.strip(), "reasoning_chars": n_reason, "finish_reason": finish, "usage": usage,
            "seconds": round(time.time() - t0, 1)}


def normalize_escape(s: str) -> str:  # from Moonshot's evaluator
    wl = " 0123456789-"
    s = re.sub(rf"\\+[{wl}]", r"\\\\" + " ", s)
    s = re.sub(rf"\\+(?![{wl}])", r"\\", s)
    return re.sub(r"\\+n", "\n", s)


def judge(cl, args, template: str, rec: dict, response: str) -> dict:
    if not response:
        return {"correct": False}
    prompt = template
    for key, value in (("{problem}", rec["problem"]), ("{reference_answer}", rec["answer"]), ("{assistant_answer}", response)):
        prompt = prompt.replace(key, normalize_escape(str(value)).strip())
    r = cl.chat.completions.create(model=args.judge, messages=[{"role": "user", "content": prompt}], temperature=0.3,
                                   max_tokens=16384, timeout=300)
    out = r.choices[0].message.content or ""
    if "[reason]" not in out or "[judge]" not in out:
        raise ValueError(f"unreadable verdict: {out[-200:]!r}")
    return {"correct": "true" in out.split("[judge]")[-1].lower()}


def retry(fn, tries: int, label: str) -> dict:
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            print(f"retry {i + 1}/{tries} {label}: {err}", flush=True)
            if getattr(e, "status_code", None) in (400, 401, 402, 403, 404, 413, 422) and i >= 1:
                break
            time.sleep(min(90, 3 * 2 ** i))
    return {"error": err}


# ------------------------------------------------------------------- results

def rate(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    n, p, z = len(rows), sum(r["correct"] for r in rows) / len(rows), 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {"accuracy": round(100 * p, 1), "n": n,
            "ci95": [round(100 * (mid - half) / (1 + z * z / n), 1), round(100 * (mid + half) / (1 + z * z / n), 1)]}


def summarize(qs: list[dict], recs: dict[str, dict]) -> dict:
    rows = [{**q, **recs[q["id"]]} for q in qs if "correct" in recs.get(q["id"], {})]
    usage = [r.get("usage") or {} for r in rows]
    return {"questions": len(qs), "graded": len(rows), "missing": len(qs) - len(rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "input_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
            "output_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
            "overall": rate(rows), "derived": rate([r for r in rows if r["derived"]]),
            "new": rate([r for r in rows if not r["derived"]]),
            "by_skill": {s: rate([r for r in rows if r["skill"] == s]) for s in sorted({q["skill"] for q in qs})}}


def push(api, folder: Path, run: str, message: str) -> None:
    for i in range(6):
        try:
            api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=folder, path_in_repo=run,
                              commit_message=f"{run}: {message}")
            return
        except Exception as e:  # noqa: BLE001 - other jobs commit to this dataset too
            print(f"upload failed ({type(e).__name__}: {str(e)[:200]})", flush=True)
            time.sleep(20 * (i + 1))


def revision_tag() -> str:
    """EXL3 quants of one model are revisions of one repo: without this they would share (and overwrite) a results folder."""
    return f"__{os.environ['EXL3_REVISION'][:8]}" if os.environ.get("EXL3_REVISION") else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--provider", required=True, help="pinned HF provider, or a label for the server behind --base-url")
    p.add_argument("--base-url", default=ROUTER)
    p.add_argument("--effort", help="reasoning_effort")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=65536, help="the evaluator's default")
    p.add_argument("--max-seconds", type=int, default=3600, help="per answer")
    p.add_argument("--tries", type=int, default=8)
    p.add_argument("--judge", default="openai/gpt-oss-120b:cerebras")
    p.add_argument("--save-seconds", type=int, default=600)
    p.add_argument("--limit", type=int, help="only the first N questions of the fixed order")
    args = p.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    template = urllib.request.urlopen(JUDGE_PROMPT_URL, timeout=60).read()
    assert hashlib.sha256(template).hexdigest() == JUDGE_PROMPT_SHA256, "the judge prompt changed"
    template = template.decode()
    args.model_id = f"{args.model}:{args.provider}" if args.base_url == ROUTER else args.model
    run = f"{args.model.split('/')[-1]}__{args.provider}__{args.effort or 'default'}" + revision_tag()
    api, folder = HfApi(), Path("results") / run
    folder.mkdir(parents=True, exist_ok=True)
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(REPO).private:
        raise SystemExit(f"{REPO} is public: refusing to upload to it")
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{run}/*"], local_dir="results")

    data, qs = load()
    qs = qs[: args.limit]
    path = folder / "answers.jsonl"
    recs = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if "correct" in r} if path.exists() else {}
    todo = [q for q in qs if q["id"] not in recs]
    print(f"Tasks: {len(qs)} in {DATASET}\n{len(qs) - len(todo)} done, {len(todo)} to go", flush=True)
    meta = {"benchmark": "perceptionbench", "model": args.model, "provider": args.provider, "effort": args.effort,
            "revision": DATASET_REV, "judge": args.judge, "max_tokens": args.max_tokens}
    cl, judge_cl, last = client(args.base_url), client(ROUTER), time.time()

    def one(q: dict) -> dict:
        rec = read(data, q)
        r = retry(lambda: ask(cl, args, messages(rec, args.base_url != ROUTER)), args.tries, q["id"])
        if "error" not in r:
            g = retry(lambda: judge(judge_cl, args, template, rec, r["response"]), 8, f"judge {q['id']}")
            r |= {"judge_error": g["error"]} if "error" in g else g
        return {"id": q["id"], **r}  # no question or gold answer

    def save(message: str) -> dict:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values()))
        s = {**meta, **summarize(qs, recs)}
        (folder / "summary.json").write_text(json.dumps(s, indent=1))
        push(api, folder, run, message)
        return s

    with ThreadPoolExecutor(args.concurrency) as pool:
        for i, fut in enumerate(as_completed([pool.submit(one, q) for q in todo]), 1):
            r = fut.result()
            recs[r["id"]] = r
            if i % 25 == 0 or i == len(todo):
                ok = [x for x in recs.values() if "correct" in x]
                mean = round(sum(x["correct"] for x in ok) / len(ok), 4) if ok else None
                # The line OpenEvals/eval-jobs-monitor reads.
                print(f"PROGRESS finished={len(recs)} scored={len(ok)} errored={len(recs) - len(ok)} mean={mean}", flush=True)
            if time.time() - last > args.save_seconds:
                save(f"{len(recs)}/{len(qs)} answers")
                last = time.time()
    s = save("finished")
    print("SUMMARY " + json.dumps(s), flush=True)
    if s["missing"]:
        sys.exit(f"{s['missing']} missing: start the same job again to fill them in")


if __name__ == "__main__":
    main()
