"""Generation speed of an OpenAI-compatible server (TabbyAPI, vLLM, ...), for servers that lack
llama-server's /completion timings (scripts/bench_llama.py).

    python3 scripts/bench_openai.py --url http://127.0.0.1:8080 [--concurrency 1,4] [--contexts 32000,128000]

For each prompt length and concurrency, streams that many /v1/completions requests at once, each a
prompt of about that many tokens of varied text, with the end-of-sequence token banned so each generates
exactly --n-predict tokens. Per request: time to first token (prompt processing) and generation tok/s
after the first token (comparable to API providers' per-request throughput). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

WORDS = ("the of and to in is that for it as with was on be by this are from or at an which have not "
         "function value return error file path list object string number test result server model token "
         "build module class import system process memory thread request response config option default").split()


def prompt(n_tokens: int, seed: int) -> str:
    rng = random.Random(seed)  # distinct per request so no prefix cache is shared
    return " ".join(rng.choice(WORDS) for _ in range(int(n_tokens * 0.95)))


def one(url: str, text: str, n_predict: int, out: list, i: int) -> None:
    body = {"prompt": text, "max_tokens": n_predict, "stream": True, "ban_eos_token": True, "ignore_eos": True,
            "temperature": 1.0}
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ch = json.loads(line[5:])
            if (ch.get("choices") or [{}])[0].get("text"):
                n += 1
                if first is None:
                    first = time.time()
    end = time.time()
    out[i] = {"ttft_s": (first or end) - t0, "chunks": n,
              "gen_tok_s": (n - 1) / (end - first) if first and end > first and n > 1 else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--concurrency", default="1,4")
    ap.add_argument("--contexts", default="32000,128000")
    ap.add_argument("--n-predict", type=int, default=512)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    seed = 0
    for ctx in map(int, a.contexts.split(",")):
        for c in map(int, a.concurrency.split(",")):
            res: list = [None] * c
            ts = []
            for i in range(c):
                seed += 1
                ts.append(threading.Thread(target=one, args=(url, prompt(ctx, seed), a.n_predict, res, i)))
            t0 = time.time()
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            wall = time.time() - t0
            g = [r["gen_tok_s"] for r in res if r and r["gen_tok_s"]]
            print("BENCH " + json.dumps({"context": ctx, "concurrency": c, "wall_s": round(wall, 1),
                  "ttft_s_mean": round(statistics.mean(r["ttft_s"] for r in res if r), 1),
                  "gen_tok_s_per_request": round(statistics.mean(g), 1) if g else None,
                  "chunks_per_request": [r["chunks"] for r in res if r]}), flush=True)


if __name__ == "__main__":
    main()
