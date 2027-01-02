# /// script
# requires-python = ">=3.10"
# dependencies = ["openai>=1.60", "huggingface_hub>=0.34", "pillow", "pyarrow"]
# ///
"""Evaluate a model on cais/hle-diamond (1,000 questions, 272 with an image) through HF Inference Providers, or any
OpenAI-compatible server with --base-url. System prompt, message layout and judge prompt are those of the official
evaluator (github.com/centerforaisafety/hle, hle_eval/).

    uv run evals/hle/run.py --model Qwen/Qwen4-35B-A3B --provider primeintellect --effort xhigh --limit 300

Questions run in one fixed order in which every prefix keeps the full set's shares of image questions and of knowledge and
reasoning questions, so --limit 300 is a subset of the full run. The dataset is gated and must not be shared: results go to a
private OpenEvals dataset, without questions or gold answers. A restarted job continues from them.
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
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROUTER = "https://router.huggingface.co/v1"
DATASET, DATASET_REV = "cais/hle-diamond", "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23"
REPO = "OpenEvals/hle-diamond-results"
SYSTEM_PROMPT = ("Your response should be in the following format:\nExplanation: {your explanation for your answer choice}\n"
                 "Answer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for your answer}")
JUDGE_PROMPT = r"""Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available."""


class BudgetExceeded(RuntimeError):
    """The next call could take the run past --max-usd: it is not sent."""


class Budget:
    """A hard spend cap (--max-usd) for paid API runs: model and judge calls together. Before a call is sent it reserves its
    worst case (the prompt, estimated high, plus max_tokens of output, at the provider's list prices); a call that would take
    spent + reserved past the cap is not sent (BudgetExceeded). After the call it is charged its reported usage; a call that
    failed without usage is charged its whole reservation (the provider may have billed it), except one the server refused
    with an HTTP error status (nothing generated): that one is charged its prompt. So the spend recorded never understates what
    was billed, and the total can't pass the cap. Cached prompt tokens are charged at the full input price. Prices are USD per
    million tokens, from the router's /v1/models (the same list the page shows)."""

    def __init__(self, max_usd: float | None, prices: dict[str, tuple[float, float]], spent: float = 0.0):
        self.max_usd, self.prices, self.spent, self.reserved = max_usd, prices, spent, 0.0
        self.lock = threading.Lock()

    def cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = self.prices[model]
        return (prompt_tokens * pin + completion_tokens * pout) / 1e6

    def call(self, model: str, prompt_estimate: int, max_tokens: int, fn):
        """fn() -> (result, usage dict or None), charged as above."""
        if self.max_usd is None:
            return fn()[0]
        worst = self.cost(model, prompt_estimate, max_tokens)
        with self.lock:
            if self.spent + self.reserved + worst > self.max_usd:
                raise BudgetExceeded(f"spent ${self.spent:.2f} + reserved ${self.reserved:.2f} + this call's worst case "
                                     f"${worst:.3f} > --max-usd {self.max_usd}")
            self.reserved += worst
        charge = worst
        try:
            result, usage = fn()
            if usage and usage.get("completion_tokens") is not None:
                charge = self.cost(model, usage.get("prompt_tokens") or prompt_estimate, usage["completion_tokens"])
            return result
        except Exception as e:
            if getattr(e, "status_code", None) is not None and not isinstance(e, TimeoutError):
                charge = self.cost(model, prompt_estimate, 0)
            raise
        finally:
            with self.lock:
                self.reserved -= worst
                self.spent += charge


def prompt_estimate(msgs: list[dict]) -> int:
    """A high estimate of a prompt's tokens for the reservation: 1 token per 2 characters of text, 3,000 per image."""
    n = 0
    for m in msgs:
        for c in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]):
            n += len(c.get("text") or "") // 2 + 1 if c["type"] == "text" else 3000
    return n + 64


def router_prices(models: list[str]) -> dict[str, tuple[float, float]]:
    """{"org/model:provider": (input, output) USD per million tokens} from the router's model list; every one must be listed."""
    import urllib.request

    data = json.load(urllib.request.urlopen(f"{ROUTER}/models", timeout=60))["data"]
    listed = {f"{m['id']}:{p['provider']}": (float(p["pricing"]["input"]), float(p["pricing"]["output"]))
              for m in data for p in m.get("providers", []) if (p.get("pricing") or {}).get("output") is not None}
    missing = [m for m in models if m not in listed]
    if missing:
        raise SystemExit(f"no router price for {', '.join(missing)}: can't enforce --max-usd")
    return {m: listed[m] for m in models}


def client(base_url: str):
    from openai import OpenAI

    if base_url != ROUTER:
        return OpenAI(base_url=base_url, api_key="local", max_retries=0)  # no HF token to other servers
    bill = os.environ.get("HF_BILL_TO")
    return OpenAI(base_url=base_url, api_key=os.environ["HF_TOKEN"], max_retries=0,
                  default_headers={"X-HF-Bill-To": bill} if bill else None)


def load() -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=DATASET_REV)
    qs = pq.read_table(path, columns=["id", "question", "image", "answer", "partition"]).to_pylist()
    strata = defaultdict(list)
    for q in qs:
        strata[q["partition"], bool(q["image"])].append(q)
    order = []
    for key in sorted(strata):
        s = sorted(strata[key], key=lambda q: hashlib.sha256(q["id"].encode()).hexdigest())
        order += [((i + 0.5) / len(s), key, q) for i, q in enumerate(s)]
    return [q for *_, q in sorted(order, key=lambda t: t[:2])]


def flat(url: str) -> str:
    """The image as every server can read it: transparency on white (llama.cpp drops the alpha channel), WebP and GIF as PNG."""
    from PIL import Image

    im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    if im.format in ("PNG", "JPEG") and im.mode in ("RGB", "L") and "transparency" not in im.info:
        return url
    im = im.convert("RGBA")
    white = Image.new("RGBA", im.size, "white")
    white.alpha_composite(im)
    out = io.BytesIO()
    white.convert("RGB").save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def messages(q: dict) -> list[dict]:
    content = [{"type": "text", "text": q["question"]}]
    if q["image"]:
        content.append({"type": "image_url", "image_url": {"url": flat(q["image"])}})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def ask(cl, args, msgs, last_try: bool = False) -> dict:
    """One streamed completion (long reasoning outlives a gateway's limit on silent connections), within --max-usd."""
    def go():
        r = _ask(cl, args, msgs, last_try)
        return r, r.get("usage")
    return args.budget.call(args.model_id, prompt_estimate(msgs), args.max_tokens, go)


def _ask(cl, args, msgs, last_try: bool = False) -> dict:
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


def judge(cl, args, q: dict, response: str) -> dict:
    if not response:
        return {"correct": False}
    prompt = JUDGE_PROMPT
    for key, value in (("{question}", q["question"]), ("{correct_answer}", q["answer"]), ("{response}", response)):
        prompt = prompt.replace(key, value)
    def go():
        r = cl.chat.completions.create(model=args.judge, messages=[{"role": "user", "content": prompt}], max_tokens=16384,
                                       extra_body={"reasoning_effort": "medium"}, timeout=300)
        return r, (r.usage.model_dump() if r.usage else None)
    r = args.budget.call(args.judge, len(prompt) // 2 + 64, 16384, go)
    out = r.choices[0].message.content or ""
    m = re.findall(r"^\W*correct\W+(yes|no)\b", out, re.M | re.I)
    if not m:
        raise ValueError(f"unreadable verdict ({len(out)} characters)")
    return {"correct": m[-1].lower() == "yes"}


def retry(fn, tries: int, label: str) -> dict:
    for i in range(tries):
        try:
            return fn()
        except BudgetExceeded as e:  # not sent: no retry (the run stops short; a relaunch with a higher cap fills it in)
            return {"error": f"BudgetExceeded: {e}"[:300]}
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
            print(f"retry {i + 1}/{tries} {label}: {err}", flush=True)
            if isinstance(e, TimeoutError) or (getattr(e, "status_code", None) in (400, 401, 402, 403, 404, 413, 422) and i >= 1):
                break  # an answer that took --max-seconds would take as long again
            time.sleep(min(90, 3 * 2 ** i))
    return {"error": err}


def rate(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    n, p, z = len(rows), sum(r["correct"] for r in rows) / len(rows), 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {"accuracy": round(100 * p, 1), "n": n,
            "ci95": [round(100 * (mid - half) / (1 + z * z / n), 1), round(100 * (mid + half) / (1 + z * z / n), 1)]}


def summarize(qs: list[dict], recs: dict[str, dict]) -> dict:
    rows = [{"partition": q["partition"], "image": bool(q["image"]), **recs[q["id"]]} for q in qs if "correct" in recs.get(q["id"], {})]
    usage = [r.get("usage") or {} for r in rows]
    return {"questions": len(qs), "graded": len(rows), "missing": len(qs) - len(rows),
            "truncated": sum(r.get("finish_reason") == "length" for r in rows), "empty": sum(r.get("response") == "" for r in rows),
            "not_sent": sum(bool(r.get("not_sent")) for r in rows),
            "input_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
            "output_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
            "overall": rate(rows), "image": rate([r for r in rows if r["image"]]), "text": rate([r for r in rows if not r["image"]]),
            "knowledge": rate([r for r in rows if r["partition"] == "knowledge"]),
            "reasoning": rate([r for r in rows if r["partition"] == "reasoning"])}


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


def attempt_tag(attempt: int) -> str:
    """Attempts 2+ of the same model and settings get their own results folder (attempt 1 keeps the plain name), so a repeat
    does not resume from, and overwrite, an earlier attempt's answers."""
    return f"__a{attempt}" if attempt > 1 else ""


def run_tag(tag: str | None) -> str:
    """A diagnostic probe of a model (e.g. other server settings on a few questions), or a real attempt on other settings than
    an earlier one (hy41acu-adq5q4's text-only attempts, tag "txt"), gets its own results folder, so it neither resumes from
    nor overwrites the model's other runs. Grading is unchanged."""
    return f"__{tag}" if tag else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--provider", required=True, help="pinned HF provider, or a label for the server behind --base-url")
    p.add_argument("--base-url", default=ROUTER)
    p.add_argument("--effort", help="reasoning_effort")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=131072)
    p.add_argument("--max-seconds", type=int, default=7200, help="per answer")
    p.add_argument("--no-images", action="store_true", help="a model that cannot read images: its image questions are not sent and count as wrong")
    p.add_argument("--tries", type=int, default=8)
    p.add_argument("--judge", default="openai/gpt-oss-120b:cerebras")
    p.add_argument("--save-seconds", type=int, default=600)
    p.add_argument("--limit", type=int, help="only the first N questions of the fixed order")
    p.add_argument("--attempt", type=int, default=1, help="attempt number: 2+ write to <run>__a<n>")
    p.add_argument("--max-usd", type=float, help="hard spend cap in USD for this results folder, model and judge together "
                   "(router runs only; counts the spend of earlier jobs on the folder, from its summary.json)")
    p.add_argument("--tag", help="diagnostic probe label: writes to <run>__<tag>, apart from the model's real attempts")
    args = p.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    args.model_id = f"{args.model}:{args.provider}" if args.base_url == ROUTER else args.model
    run = f"{args.model.split('/')[-1]}__{args.provider}__{args.effort or 'default'}" + revision_tag() + attempt_tag(args.attempt) + run_tag(args.tag)
    api, folder = HfApi(), Path("results") / run
    folder.mkdir(parents=True, exist_ok=True)
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(REPO).private:
        raise SystemExit(f"{REPO} is public: refusing to upload to it")
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{run}/*"], local_dir="results")

    prev = folder / "summary.json"
    spent0 = (json.loads(prev.read_text()).get("spend_usd") or 0.0) if prev.exists() else 0.0
    if args.max_usd is not None and args.base_url != ROUTER:
        raise SystemExit("--max-usd needs router prices: use it for router runs only")
    prices = router_prices([args.model_id, args.judge]) if args.max_usd is not None else {}
    args.budget = Budget(args.max_usd, prices, spent0)
    if args.max_usd is not None:
        print(f"Spend cap ${args.max_usd:.2f}, ${spent0:.2f} spent by earlier jobs on {run}; prices {prices}", flush=True)
    qs = load()[: args.limit]
    path = folder / "answers.jsonl"
    recs = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if "correct" in r} if path.exists() else {}
    todo = [q for q in qs if q["id"] not in recs]
    print(f"Tasks: {len(qs)} in {DATASET}\n{len(qs) - len(todo)} done, {len(todo)} to go", flush=True)
    meta = {"benchmark": "hle-diamond", "model": args.model, "provider": args.provider, "effort": args.effort,
            "revision": DATASET_REV, "judge": args.judge, "max_tokens": args.max_tokens, "no_images": args.no_images,
            "attempt": args.attempt, "tag": args.tag}
    if args.no_images:  # spelled out for whoever reads the score: out of all the questions, not the text ones
        meta["image_questions"] = "not sent (text-only run); graded wrong and counted in overall"
    cl, judge_cl, last = client(args.base_url), client(ROUTER), time.time()

    def one(q: dict) -> dict:
        if args.no_images and q["image"]:
            return {"id": q["id"], "correct": False, "not_sent": "no image input"}
        msgs = messages(q)
        r = retry(lambda: ask(cl, args, msgs), args.tries, q["id"])
        if r.get("error", "").startswith("ValueError: empty answer"):  # it never answers this one: wrong
            r = retry(lambda: ask(cl, args, msgs, last_try=True), args.tries, q["id"])
        if "error" not in r:
            g = retry(lambda: judge(judge_cl, args, q, r["response"]), 8, f"judge {q['id']}")
            r |= {"judge_error": g["error"]} if "error" in g else g
        return {"id": q["id"], **r}  # no question or gold answer

    def save(message: str) -> dict:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs.values()))
        s = {**meta, **summarize(qs, recs)}
        if args.max_usd is not None:
            s |= {"max_usd": args.max_usd, "spend_usd": round(args.budget.spent, 4), "prices_usd_per_mtok": args.budget.prices}
        (folder / "summary.json").write_text(json.dumps(s, indent=1))
        push(api, folder, run, message)
        return s

    with ThreadPoolExecutor(args.concurrency) as pool:
        for i, fut in enumerate(as_completed([pool.submit(one, q) for q in todo]), 1):
            r = fut.result()
            recs[r["id"]] = r
            if i % 10 == 0 or i == len(todo):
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
