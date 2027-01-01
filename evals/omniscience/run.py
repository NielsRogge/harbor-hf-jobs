# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.60", "huggingface_hub>=0.34"]
# ///
"""Evaluate a model on AA-Omniscience-Public v1.1 (300 questions) through HF Inference Providers, or any
OpenAI-compatible server with --base-url. Prompts and grader template come from the dataset card.

    uv run evals/omniscience/run.py --model zai-org/GLM-5.4 --provider baseten --effort max --attempts 3

Results go to a private OpenEvals dataset every few minutes; a restarted job continues from them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROUTER = "https://router.huggingface.co/v1"
OMNI = ("ArtificialAnalysis/AA-Omniscience-Public-v1.1", "1f9cbcec472000b28f9782205f1ef9498b45bd21")
REPO = "OpenEvals/aa-omniscience-results"


def client(base_url: str):
    from openai import OpenAI

    if base_url != ROUTER:
        return OpenAI(base_url=base_url, api_key="local", max_retries=0)  # no HF token to other servers
    bill = os.environ.get("HF_BILL_TO")
    return OpenAI(base_url=base_url, api_key=os.environ["HF_TOKEN"], max_retries=0,
                  default_headers={"X-HF-Bill-To": bill} if bill else None)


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


def ask(cl, args, msgs, last_try: bool = False) -> dict:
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
    if not answer.strip() and finish != "length" and not last_try:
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


def summarize(qs: list[dict], recs: dict[str, dict]) -> dict:
    rows = [recs[q["id"]] for q in qs if "grade" in recs.get(q["id"], {})]
    n, c = len(rows), {g: sum(r["grade"] == g for r in rows) for g in "ABCD"}
    usage = [r.get("usage") or {} for r in rows]
    out = {"questions": len(qs), "graded": n, "missing": len(qs) - n, "truncated": sum(r["finish_reason"] == "length" for r in rows),
           "empty": sum(not r["response"] for r in rows),
           "input_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
           "output_tokens": sum(u.get("completion_tokens") or 0 for u in usage)}
    if n:
        out.update(index=round(100 * (c["A"] - c["B"]) / n, 1), accuracy=round(100 * c["A"] / n, 1),
                   hallucination_rate=round(100 * c["B"] / (n - c["A"]), 1) if n > c["A"] else 0.0,
                   correct=c["A"], incorrect=c["B"], partial=c["C"], not_attempted=c["D"])
    return out


def evaluate(args, meta: dict) -> int:
    qs, template = load()
    if args.limit:
        qs = qs[:: max(1, len(qs) // args.limit)][: args.limit]
    print(f"Tasks: {len(qs)} in {OMNI[0]}", flush=True)
    cl, judge_cl, missing, right, seen = client(args.base_url), client(ROUTER), 0, 0, 0
    for attempt in range(1, args.attempts + 1):
        st = Store(REPO, f"{args.run}/attempt-{attempt}", not args.no_upload)
        path = st.dir / "answers.jsonl"
        recs = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if "grade" in r} if path.exists() else {}
        todo = [q for q in qs if q["id"] not in recs]
        print(f"attempt {attempt}: {len(recs)} done, {len(todo)} to go", flush=True)
        lock, last = threading.Lock(), time.time()

        def one(q):
            msgs = [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["question"]}]
            r = retry(lambda: ask(cl, args, msgs), args.tries, q["id"])
            if r.get("error", "").startswith("ValueError: empty answer"):  # small models: it never answers, so not attempted
                r = retry(lambda: ask(cl, args, msgs, last_try=True), args.tries, q["id"])
            if "error" not in r:
                g = retry(lambda: judge(judge_cl, args, template, q, r["response"]), 8, f"judge {q['id']}")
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
                    # The line OpenEvals/eval-jobs-monitor reads; mean is the share correct.
                    print(f"PROGRESS finished={seen + len(recs)} scored={scored} errored={seen + len(recs) - scored} "
                          f"mean={round(ok / scored, 4) if scored else None}", flush=True)
                if time.time() - last > args.save_seconds:
                    save(f"{len(recs)}/{len(qs)} answers")
                    last = time.time()
        s = save("finished")
        missing, right, seen = missing + s["missing"], right + s.get("correct", 0), seen + len(qs)
        print("SUMMARY " + json.dumps(s), flush=True)
    return missing


def revision_tag() -> str:
    """EXL3 quants of one model are revisions of one repo: without this they would share (and overwrite) a results folder."""
    return f"__{os.environ['EXL3_REVISION'][:8]}" if os.environ.get("EXL3_REVISION") else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--provider", required=True, help="pinned HF provider, or a label for the server behind --base-url")
    p.add_argument("--base-url", default=ROUTER)
    p.add_argument("--effort", help="reasoning_effort")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--max-seconds", type=int, default=7200, help="per answer")
    p.add_argument("--tries", type=int, default=8)
    p.add_argument("--judge", default="openai/gpt-oss-120b:cerebras")
    p.add_argument("--save-seconds", type=int, default=600)
    p.add_argument("--limit", type=int, help="smoke test: this many questions, stored apart from the real runs")
    p.add_argument("--no-upload", action="store_true")
    args = p.parse_args()
    args.model_id = f"{args.model}:{args.provider}" if args.base_url == ROUTER else args.model
    args.run = f"{args.model.split('/')[-1]}__{args.provider}__{args.effort or 'default'}" + revision_tag() + (f"__limit{args.limit}" if args.limit else "")
    missing = evaluate(args, {"benchmark": "aa-omniscience", "model": args.model, "provider": args.provider, "effort": args.effort,
                              "revision": OMNI[1], "max_tokens": args.max_tokens, "judge": args.judge})
    if missing:
        sys.exit(f"{missing} missing: start the same job again to fill them in")


if __name__ == "__main__":
    main()
