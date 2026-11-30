# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "openai>=1.40",
#     "datasets>=3.0",
#     "huggingface_hub>=0.30",
#     "ifbench @ git+https://github.com/allenai/IFBench@488918665d53f867fa908a293769ec6e71e74aec",
# ]
# ///
"""Evaluate a model served by HF Inference Providers on IFBench (allenai/IFBench_test).

Generation goes through the HF router (OpenAI-compatible); scoring uses Ai2's own
verifier functions (the `ifbench` package, pinned to a commit) and mirrors
`evaluation_lib.test_instruction_following_{strict,loose}` from github.com/allenai/IFBench.

Headline metric (per the dataset's eval.yaml): prompt-level loose accuracy.

Usage:
    export HF_TOKEN=hf_...
    uv run evals/ifbench/ifbench_eval.py --model thinkingmachines/Inkling-2-Mini --provider primeintellect
    uv run evals/ifbench/ifbench_eval.py ... --limit 5            # smoke test
    uv run evals/ifbench/ifbench_eval.py ... --score-only         # re-score cached responses
    uv run evals/ifbench/ifbench_eval.py ... --push-to-hub you/ifbench-results

Responses are cached in <out>/responses.jsonl, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "allenai/IFBench_test"
ROUTER_URL = "https://router.huggingface.co/v1"
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


# --------------------------------------------------------------------------- data

def load_examples(limit: int | None) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")
    examples = []
    for row in ds:
        # The parquet schema unions all kwarg names, so every kwargs dict carries every
        # key with None for the unused ones. Ai2's scorer only accepts the real ones.
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]
        examples.append({
            "key": row["key"],
            "prompt": row["prompt"],
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": kwargs,
        })
    return examples[:limit] if limit else examples


# --------------------------------------------------------------------- generation

def extract_answer(message) -> tuple[str, str | None]:
    """Return (answer, reasoning). Reasoning is dropped from the scored answer."""
    content = message.content or ""
    extra = getattr(message, "model_extra", None) or {}
    reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    if "<think>" in content or "</think>" in content:
        inline = "\n".join(m[7:-8] for m in THINK_RE.findall(content))
        content = THINK_RE.sub("", content)
        # An unclosed <think> means the answer never started; a lone </think> means
        # the opening tag was in the prompt template, so keep only what follows.
        if "<think>" in content:
            content = ""
        elif "</think>" in content:
            inline += content.split("</think>")[0]
            content = content.split("</think>", 1)[1]
        reasoning = reasoning or inline or None
    return content.strip(), reasoning


def generate_one(client, args, ex: dict) -> dict:
    extra_body = {}
    if args.reasoning_effort:
        extra_body["reasoning_effort"] = args.reasoning_effort
    last_err = None
    for attempt in range(args.retries):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(
                model=args.model_id,
                messages=[{"role": "user", "content": ex["prompt"]}],
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=extra_body or None,
                timeout=args.timeout,
            )
            choice = resp.choices[0]
            answer, reasoning = extract_answer(choice.message)
            return {
                "key": ex["key"],
                "prompt": ex["prompt"],
                "response": answer,
                "reasoning": reasoning,
                "raw_content": choice.message.content,
                "finish_reason": choice.finish_reason,
                "usage": resp.usage.model_dump() if resp.usage else None,
                "provider_model": resp.model,
                "latency_s": round(time.time() - t0, 2),
            }
        except Exception as e:  # noqa: BLE001 - retry anything transient
            last_err = e
            time.sleep(min(60, 2 ** attempt * 2))
    return {"key": ex["key"], "prompt": ex["prompt"], "response": None,
            "error": f"{type(last_err).__name__}: {last_err}"}


def generate(examples: list[dict], args, cache: Path) -> dict[str, dict]:
    from openai import OpenAI

    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("response") is not None:  # retry earlier failures
                done[rec["key"]] = rec
    todo = [ex for ex in examples if ex["key"] not in done]
    print(f"{len(done)} cached, {len(todo)} to generate with {args.model_id}", file=sys.stderr)
    if not todo:
        return done

    client = OpenAI(base_url=ROUTER_URL, api_key=os.environ["HF_TOKEN"],
                    default_headers={"X-HF-Bill-To": args.bill_to} if args.bill_to else None)
    with cache.open("a") as f, ThreadPoolExecutor(args.concurrency) as pool:
        futures = [pool.submit(generate_one, client, args, ex) for ex in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if rec.get("response") is not None:
                done[rec["key"]] = rec
            status = rec.get("error") or rec.get("finish_reason")
            print(f"[{i}/{len(todo)}] key={rec['key']} {status}", file=sys.stderr)
    return done


# ------------------------------------------------------------------------ scoring

def _checkers(ex: dict):
    from ifbench import instructions_registry

    for instruction_id, kwargs in zip(ex["instruction_id_list"], ex["kwargs"]):
        checker = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        checker.build_description(**kwargs)
        cargs = checker.get_instruction_args()
        if cargs and "prompt" in cargs:
            checker.build_description(prompt=ex["prompt"])
        yield checker


def loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    first, last, both = ("\n".join(x).strip() for x in (r[1:], r[:-1], r[1:-1]))
    return [response, response.replace("*", ""), first, last, both,
            first.replace("*", ""), last.replace("*", ""), both.replace("*", "")]


def score(ex: dict, response: str | None) -> dict:
    n = len(ex["instruction_id_list"])
    if not response or not response.strip():
        return {"strict": [False] * n, "loose": [False] * n}
    strict = [bool(c.check_following(response)) for c in _checkers(ex)]
    variants = [v for v in loose_variants(response) if v.strip()]
    loose = [any(c.check_following(v) for v in variants) for c in _checkers(ex)]
    return {"strict": strict, "loose": loose}


def summarize(rows: list[dict]) -> dict:
    out = {"num_prompts": len(rows)}
    for mode in ("strict", "loose"):
        prompt_ok = [all(r[mode]) for r in rows]
        inst = [x for r in rows for x in r[mode]]
        out[f"prompt_level_{mode}"] = 100 * sum(prompt_ok) / len(rows)
        out[f"instruction_level_{mode}"] = 100 * sum(inst) / len(inst)
    return out


# ---------------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--provider", default="primeintellect",
                   help="Pin a provider for reproducibility; 'auto' lets the router choose.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Inkling-2-Mini's generation_config uses 1.0; greedy (0, as in the IFBench "
                        "paper) sends it into reasoning loops on ~37%% of prompts.")
    p.add_argument("--max-tokens", type=int, default=32768,
                   help="Generous budget so reasoning doesn't truncate the answer.")
    p.add_argument("--reasoning-effort", default=None,
                   help="Passed through as reasoning_effort (model default 0.9 if unset).")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=None, help="Output dir (default: results/<model>__<provider>)")
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--bill-to", default=os.environ.get("HF_BILL_TO"),
                   help="Org to bill Inference Providers usage to (X-HF-Bill-To).")
    p.add_argument("--push-to-hub", default=None, help="Dataset repo to upload results to.")
    p.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    args.model_id = args.model if args.provider == "auto" else f"{args.model}:{args.provider}"
    tag = f"{args.model.replace('/', '__')}__{args.provider}__t{args.temperature:g}"
    if args.reasoning_effort:
        tag += f"__effort-{args.reasoning_effort}"
    out = Path(args.out or f"results/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "responses.jsonl"

    examples = load_examples(args.limit)
    if args.score_only:
        recs = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("response") is not None:
                    recs[rec["key"]] = rec
    else:
        recs = generate(examples, args, cache)

    rows = []
    for ex in examples:
        rec = recs.get(ex["key"], {})
        s = score(ex, rec.get("response"))
        rows.append({
            "key": ex["key"],
            "instruction_id_list": ex["instruction_id_list"],
            "strict": s["strict"],
            "loose": s["loose"],
            "follow_all_loose": all(s["loose"]),
            "missing": rec.get("response") is None,
            "finish_reason": rec.get("finish_reason"),
            "completion_tokens": (rec.get("usage") or {}).get("completion_tokens"),
            "response": rec.get("response"),
        })

    summary = summarize(rows)
    summary.update({
        "model": args.model,
        "provider": args.provider,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "missing_responses": sum(r["missing"] for r in rows),
        "truncated_responses": sum(r["finish_reason"] == "length" for r in rows),
        "empty_responses": sum(not r["missing"] and not (r["response"] or "").strip() for r in rows),
        "completion_tokens_total": sum(r["completion_tokens"] or 0 for r in rows),
        "dataset": DATASET,
        "scorer": "allenai/IFBench@488918665d53f867fa908a293769ec6e71e74aec",
    })
    with (out / "scores.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to_hub, repo_type="dataset", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=args.push_to_hub, repo_type="dataset", folder_path=str(out),
                          path_in_repo=tag, commit_message=f"IFBench results: {tag}")
        print(f"Uploaded to https://huggingface.co/datasets/{args.push_to_hub}/tree/main/{tag}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
