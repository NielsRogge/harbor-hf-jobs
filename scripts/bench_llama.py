"""Per-request generation speed of a running llama-server under concurrent load.

    python3 scripts/bench_llama.py --url http://127.0.0.1:8080 [--concurrency 1,8]
        [--contexts 16000,128000] [--n-predict 512]

For each prompt length and concurrency level it first prefills one distinct prompt per request
(so each slot holds its prompt in the KV cache, as in an agent loop where ~99% of prompt tokens
are cached), then sends all requests at once with the prompt cached and a fixed output length
(ignore_eos), and reports the server's timings per request: generation tok/s (comparable to API
providers' per-request throughput). Prefill speed is reported from the prefill phase. Run inside a GPU job with LLAMA_BENCH=1 (scripts/serve_llama.sh).
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at "
         "which but have an they you were her she there been one all we their has would when "
         "if more no out so said what up its about into than them can only other new some could "
         "time these two may then do first any my now such like our over man me even most made "
         "after also did many before must through back years where much your way well down").split()


def post(url: str, body: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def make_prompt(url: str, n_tokens: int, seed: int) -> str:
    """Filler text of about n_tokens tokens (checked with /tokenize), unique per seed."""
    rng = random.Random(seed)
    text = f"Document {seed}. " + " ".join(rng.choice(WORDS) for _ in range(n_tokens))
    n = len(post(f"{url}/tokenize", {"content": text})["tokens"])
    words = text.split(" ")
    if n > n_tokens:  # trim proportionally
        text = " ".join(words[: int(len(words) * n_tokens / n)])
    return text + "\n\nContinue the document:"


def one(url: str, prompt: str, n_predict: int, slot: int) -> dict:
    t0 = time.time()
    r = post(f"{url}/completion", {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True,
                                   "cache_prompt": True, "id_slot": slot, "temperature": 1.0})
    t = r.get("timings", {})
    return {"wall_s": time.time() - t0, "prompt_n": t.get("prompt_n"),
            "prompt_tok_s": t.get("prompt_per_second"), "gen_n": t.get("predicted_n"),
            "gen_tok_s": t.get("predicted_per_second")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--concurrency", default="1,8")
    ap.add_argument("--contexts", default="32000,128000")
    ap.add_argument("--n-predict", type=int, default=512)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    props = json.load(urllib.request.urlopen(f"{url}/props"))
    print("server:", {k: props.get(k) for k in ("total_slots", "model_path", "build_info")})
    names = sorted({line.split("{")[0].split(" ")[0] for line in
                    urllib.request.urlopen(f"{url}/metrics").read().decode().splitlines()
                    if line.startswith("llamacpp:")})
    print("metrics:", names)
    # Warm-up (first requests pay one-time CUDA setup).
    one(url, make_prompt(url, 8000, seed=1), 64, slot=0)

    rows = []
    for ctx in [int(x) for x in a.contexts.split(",")]:
        for conc in [int(x) for x in a.concurrency.split(",")]:
            prompts = [make_prompt(url, ctx, seed=1000 * ctx + 10 * conc + i) for i in range(conc)]
            # Prefill: one prompt per slot, one at a time, cached in that slot.
            pre = [one(url, p, 1, slot=i) for i, p in enumerate(prompts)]
            pp = [r["prompt_tok_s"] for r in pre if r["prompt_tok_s"]]
            t0 = time.time()
            with ThreadPoolExecutor(conc) as ex:
                res = list(ex.map(lambda ip: one(url, ip[1], a.n_predict, slot=ip[0]), enumerate(prompts)))
            wall = time.time() - t0
            gen = [r["gen_tok_s"] for r in res if r["gen_tok_s"]]
            row = {"context": ctx, "concurrency": conc,
                   "gen_tok_s_per_request_median": round(statistics.median(gen), 1),
                   "gen_tok_s_per_request_min": round(min(gen), 1),
                   "gen_tok_s_aggregate": round(sum(r["gen_n"] for r in res) / wall, 1),
                   "prompt_tok_s_per_request_median": round(statistics.median(pp), 1),
                   "uncached_prompt_tokens_max": max(r["prompt_n"] or 0 for r in res),
                   "wall_s": round(wall, 1)}
            rows.append(row)
            print("BENCH", json.dumps(row), flush=True)

    print("\n| prompt tokens | concurrent requests | gen tok/s per request (median / min) | "
          "gen tok/s total | prefill tok/s (one at a time) | wall s |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['context']} | {r['concurrency']} | {r['gen_tok_s_per_request_median']} / "
              f"{r['gen_tok_s_per_request_min']} | {r['gen_tok_s_aggregate']} | "
              f"{r['prompt_tok_s_per_request_median']} | {r['wall_s']} |")


if __name__ == "__main__":
    main()
