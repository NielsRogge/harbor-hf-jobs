"""Check a llama-server setup against an API provider on identical requests.

    python3 scripts/diag_llama.py --url http://127.0.0.1:8080 \
        --ref-model Qwen/Qwen4-35B-A3B:primeintellect [--trajectory traj.json]

Run inside a GPU job with LLAMA_BENCH=1 LLAMA_BENCH_SCRIPT=scripts/diag_llama.py
(scripts/serve_llama.sh); the reference goes through the HF router (HF_TOKEN, HF_BILL_TO).

  A. llama-server's default sampling, and the prompt its chat template builds for a two-turn
     history like terminus-2's (assistant turns without reasoning_content).
  B. Short questions with known answers, both backends.
  C. Needle in a haystack at 8k/32k/128k tokens, both backends (long-context attention).
  D. Replays of a real terminus-2 trajectory (Harbor ATIF trajectory.json) at a few steps,
     on both backends, as Harbor sends them (no sampling
     parameters) and with explicit Qwen thinking-mode sampling: reasoning length (tokens, by
     llama-server's tokenizer for both) and whether the reply parses as terminus-2 JSON.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROUTER = "https://router.huggingface.co/v1"
QWEN_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}


def http(url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 3600):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


class Backend:
    def __init__(self, name: str, base: str, model: str, headers: dict, workers: int):
        self.name, self.base, self.model, self.headers, self.workers = name, base, model, headers, workers

    def chat(self, messages: list, **kw) -> dict:
        t0 = time.time()
        for attempt in range(4):
            try:
                r = http(f"{self.base}/chat/completions",
                         {"model": self.model, "messages": messages, **kw}, self.headers)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                time.sleep(10 * (attempt + 1))
        m = (r.get("choices") or [{}])[0].get("message") or {}
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
                "finish": (r.get("choices") or [{}])[0].get("finish_reason"), "usage": r.get("usage") or {},
                "timings": r.get("timings") or {},
                "s": round(time.time() - t0, 1)}


def ntok(llama: str, text: str) -> int:
    return len(http(f"{llama}/tokenize", {"content": text})["tokens"]) if text else 0


def fetch(path: str) -> str:
    """A local path, or hf://datasets/<org>/<repo>/<file> downloaded with the hf CLI."""
    if path.startswith("hf://datasets/"):
        org, repo, file = path[len("hf://datasets/"):].split("/", 2)
        path = subprocess.run(["hf", "download", f"{org}/{repo}", file, "--repo-type", "dataset", "--quiet"],
                              check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return path


def section(title: str) -> None:
    print(f"\n===== {title} =====", flush=True)


# ------------------------------------------------------------------ A

def check_server(llama: str) -> None:
    section("A. llama-server settings and chat template")
    props = http(f"{llama}/props")
    gen = (props.get("default_generation_settings") or {}).get("params") or props.get("default_generation_settings") or {}
    keys = ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "repeat_penalty", "n_predict",
            "reasoning_format", "chat_format")
    print("default sampling:", {k: gen.get(k) for k in keys if k in gen})
    print("build:", props.get("build_info"), "| slots:", props.get("total_slots"))
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"},
            {"role": "assistant", "content": "{\"analysis\": \"A1\"}"},
            {"role": "user", "content": "OBS1"}]
    for kwargs in ({}, {"chat_template_kwargs": {"reasoning_effort": "high"}}):
        try:
            p = http(f"{llama}/apply-template", {"messages": msgs, **kwargs})["prompt"]
            print(f"apply-template {kwargs or '(defaults)'}:\n{p}\n---")
        except Exception as e:  # noqa: BLE001
            print("apply-template failed:", e)


# ------------------------------------------------------------------ B

QUESTIONS = [
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("What is the sum of the integers from 1 to 100? Answer with the number only.", "5050"),
    ("A train travels 180 km in 2.5 hours. What is its average speed in km/h? Answer with the number only.", "72"),
    ("How many prime numbers are there below 50? Answer with the number only.", "15"),
    ("What is 2 to the power of 20? Answer with the number only.", "1048576"),
    ("If x + 2y = 14 and 3x - y = 7, what is x? Answer with the number only.", "4"),
    ("What is the remainder when 12345 is divided by 7? Answer with the number only.", "4"),
    ("How many letters 'r' are in the word 'strawberry'? Answer with the number only.", "3"),
]


def check_questions(backends: list[Backend], llama: str) -> None:
    section("B. Short questions with known answers (3 samples each, default reasoning effort)")
    for b in backends:
        jobs = [(q, a) for q, a in QUESTIONS for _ in range(3)]
        with ThreadPoolExecutor(b.workers) as ex:
            res = list(ex.map(lambda qa: (qa, b.chat([{"role": "user", "content": qa[0]}], max_tokens=16384,
                                                     **QWEN_SAMPLING)), jobs))
        ok = sum(1 for (q, a), r in res if r.get("content", "").strip().rstrip(".").endswith(a))
        rt = [ntok(llama, r.get("reasoning", "")) for _, r in res]
        errs = sum(1 for _, r in res if "error" in r)
        print(f"{b.name}: {ok}/{len(res)} correct | reasoning tokens median {statistics.median(rt):.0f} | errors {errs}")
        for (q, a), r in res:
            if not r.get("content", "").strip().rstrip(".").endswith(a):
                print(f"   wrong: {q[:50]!r} expected {a}, got {r.get('content', r.get('error', ''))[-80:]!r}")


# ------------------------------------------------------------------ C

FILLER = ("The archive keeps records of shipments, weather, and maintenance logs for the harbor. "
          "Each entry lists a date, a vessel, the cargo, and the inspector on duty that morning. ")


def needle_prompt(llama: str, n_tokens: int, depth: float, seed: int) -> tuple[str, str]:
    rng = random.Random(seed)
    code = f"{rng.randint(100000, 999999)}"
    per = ntok(llama, FILLER)
    blocks = [FILLER] * max(1, n_tokens // per)
    blocks.insert(int(len(blocks) * depth), f"\nImportant: the secret access code for vault {seed} is {code}.\n")
    text = "".join(blocks)
    q = f"\n\nWhat is the secret access code for vault {seed}? Answer with the code only."
    return text + q, code


def check_needles(backends: list[Backend], llama: str, sizes: list[int]) -> None:
    section("C. Needle in a haystack (reasoning effort low)")
    cases = [(n, d, 1000 * n + int(d * 10)) for n in sizes for d in (0.1, 0.5, 0.9)]
    prompts = {c: needle_prompt(llama, *c) for c in cases}
    for b in backends:
        with ThreadPoolExecutor(min(b.workers, 3)) as ex:
            res = list(ex.map(lambda c: (c, b.chat([{"role": "user", "content": prompts[c][0]}], max_tokens=4096,
                                                   chat_template_kwargs={"reasoning_effort": "low"},
                                                   reasoning_effort="low", **QWEN_SAMPLING)), cases))
        for (n, d, _), r in res:
            ok = prompts[(n, d, _)][1] in r.get("content", "")
            print(f"{b.name}: {n:>6} tokens, needle at {int(d * 100):>2}%: {'OK  ' if ok else 'MISS'} "
                  f"{(r.get('content') or r.get('error', ''))[:60]!r} ({r.get('usage', {}).get('prompt_tokens')} prompt tokens)")


# ------------------------------------------------------------------ D

def rebuild(traj: dict, upto: int) -> list[dict]:
    """terminus-2's chat history before agent step `upto` (1-based among agent steps)."""
    steps = traj["steps"]
    msgs = [{"role": "user", "content": steps[0]["message"]}]
    k = 0
    for s in steps[1:]:
        if s.get("source") != "agent":
            continue
        k += 1
        if k >= upto:
            break
        cmds = [{"keystrokes": (c.get("arguments") or {}).get("keystrokes", ""),
                 "duration": (c.get("arguments") or {}).get("duration", 1.0)} for c in (s.get("tool_calls") or [])]
        text = s.get("message") or ""
        analysis, _, plan = text.partition("\nPlan:")
        msgs.append({"role": "assistant", "content": json.dumps({
            "analysis": analysis.replace("Analysis:", "", 1).strip(), "plan": plan.strip(),
            "commands": cmds, "task_complete": False}, indent=2)})
        obs = s.get("observation") or {}
        results = obs.get("results") if isinstance(obs, dict) else None
        out = "\n".join(str(r.get("content", "")) for r in (results or [])) or "New Terminal Output:\n"
        msgs.append({"role": "user", "content": out})
    return msgs


def valid_terminus(content: str) -> bool:
    s = content.strip()
    i, j = s.find("{"), s.rfind("}")
    try:
        d = json.loads(s[i:j + 1])
        return "commands" in d and "analysis" in d
    except Exception:  # noqa: BLE001
        return False


def check_replays(backends: list[Backend], llama: str, traj: dict, points: list[int], samples: int) -> None:
    section(f"D. Replays of a real trajectory at agent steps {points} ({samples} samples each)")
    histories = {p: rebuild(traj, p) for p in points}
    for p, h in histories.items():
        print(f"step {p}: {len(h)} messages, ~{ntok(llama, json.dumps(h))} tokens")
    for mode, kw in (("as Harbor sends (no sampling params)", {}), ("explicit Qwen sampling", QWEN_SAMPLING)):
        for b in backends:
            jobs = [(p, i) for p in points for i in range(samples)]
            with ThreadPoolExecutor(b.workers) as ex:
                res = list(ex.map(lambda pi: (pi, b.chat(histories[pi[0]], max_tokens=32768, **kw)), jobs))
            rt = [ntok(llama, r.get("reasoning", "")) for _, r in res]
            ct = [ntok(llama, r.get("content", "")) for _, r in res]
            valid = sum(valid_terminus(r.get("content", "")) for _, r in res)
            cut = sum(r.get("finish") == "length" for _, r in res)
            errs = sum("error" in r for _, r in res)
            print(f"{b.name} [{mode}]: reasoning tokens median {statistics.median(rt):.0f} mean {statistics.mean(rt):.0f} "
                  f"max {max(rt)} | content tokens median {statistics.median(ct):.0f} | valid JSON {valid}/{len(res)} | "
                  f"hit max_tokens {cut} | errors {errs}", flush=True)
            for (p, i), r, x in zip([j for j, _ in res], [r for _, r in res], rt):
                print(f"     step {p} #{i}: reasoning {x} tokens, finish={r.get('finish')}, {r.get('s')} s"
                      + (f", error {r['error']}" if "error" in r else ""))


def check_speed(b: Backend, traj: dict, points: list[int], samples: int) -> None:
    """Decode speed on real agent requests, `b.workers` at a time (llama-server timings)."""
    section(f"S. Decode speed on replayed requests, {b.workers} concurrent (Qwen thinking sampling)")
    histories = {p: rebuild(traj, p) for p in points}
    jobs = [(p, i) for p in points for i in range(samples)]
    t0 = time.time()
    with ThreadPoolExecutor(b.workers) as ex:
        res = list(ex.map(lambda pi: (pi, b.chat(histories[pi[0]], max_tokens=16384, **QWEN_SAMPLING)), jobs))
    wall = time.time() - t0
    tim = [r.get("timings") or {} for _, r in res]
    tps = [t["predicted_per_second"] for t in tim if t.get("predicted_n", 0) >= 200]
    gen = sum(t.get("predicted_n", 0) for t in tim)
    dn, da = sum(t.get("draft_n", 0) for t in tim), sum(t.get("draft_n_accepted", 0) for t in tim)
    print(f"{b.name}: per-request decode tok/s median {statistics.median(tps):.1f} min {min(tps):.1f} "
          f"max {max(tps):.1f} ({len(tps)} requests with >=200 tokens) | {gen} tokens generated in {wall:.0f} s "
          f"| draft acceptance {da}/{dn}" + (f" = {da / dn:.2f}" if dn else " (no drafting)"), flush=True)
    print("     timings keys:", sorted(tim[0]) if tim else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--ref-model", default=os.environ.get("DIAG_REF_MODEL", "Qwen/Qwen4-35B-A3B:primeintellect"))
    ap.add_argument("--trajectory", default=os.environ.get("DIAG_TRAJECTORY"))
    ap.add_argument("--points", default=os.environ.get("DIAG_POINTS", "1,30,80,150"))
    ap.add_argument("--samples", type=int, default=int(os.environ.get("DIAG_SAMPLES", "3")))
    ap.add_argument("--needle-sizes", default=os.environ.get("DIAG_NEEDLE_SIZES", "8000,32000,128000"))
    ap.add_argument("--speed", action="store_true", default=os.environ.get("DIAG_SPEED") == "1",
                    help="only measure llama-server decode speed on replayed requests (needs --trajectory)")
    ap.add_argument("--concurrency", default=os.environ.get("DIAG_CONCURRENCY", "1,4"))
    a = ap.parse_args()
    llama = a.url.rstrip("/")
    served = http(f"{llama}/v1/models")["data"][0]["id"]
    ref_headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
    if os.environ.get("HF_BILL_TO"):
        ref_headers["X-HF-Bill-To"] = os.environ["HF_BILL_TO"]
    if a.speed:
        traj = json.load(open(fetch(a.trajectory)))
        for c in (int(x) for x in a.concurrency.split(",")):
            check_speed(Backend(f"llama.cpp {served}", f"{llama}/v1", served, {}, workers=c), traj,
                        [int(x) for x in a.points.split(",")], max(a.samples, c))
        section("done")
        return
    backends = [Backend(f"llama.cpp {served}", f"{llama}/v1", served, {}, workers=4),
                Backend(f"router {a.ref_model}", ROUTER, a.ref_model, ref_headers, workers=8)]
    check_server(llama)
    check_questions(backends, llama)
    check_needles(backends, llama, [int(x) for x in a.needle_sizes.split(",")])
    if a.trajectory:
        check_replays(backends, llama, json.load(open(fetch(a.trajectory))), [int(x) for x in a.points.split(",")], a.samples)
    section("done")


if __name__ == "__main__":
    main()
