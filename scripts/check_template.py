#!/usr/bin/env python3
"""Check, before queueing a model, that a chat template keeps earlier assistant reasoning as the official one does.

Renders the canned agent conversation of harbor_hf/reasoning_history.py (marked reasoning in an earlier user turn and in
the current tool loop) offline with jinja2, and prints keep / last-turn / strip / other for each source:

    python scripts/check_template.py --row nemo-q8                      # served (from models.yaml) vs official
    python scripts/check_template.py --gguf unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q8_K_XL:UD-Q8_K_XL \\
        --official mistral:mistralai/NemoChonk-Nano-95B-A7B-Preview
    python scripts/check_template.py --template-file harbor_hf/templates/nemochonk_tools.jinja --official hf:Qwen/...
    python scripts/check_template.py --official hf:Qwen/Qwen4-35B-A3B   # just the official behaviour

Policy: keep earlier reasoning wherever the template can. A template that reads preserve_thinking (or clear_thinking,
drop_thinking, ...: harbor_hf/reasoning_history.PRESERVE_KWARGS) is rendered both with its defaults and with those kwargs
set to keep, which is what our serving passes (llama-server's default --reasoning-preserve; scripts/serve_vllm.sh). The
expected value is the official template's with the kwargs set.

Sources: gguf:REPO:QUANT[:SUBDIR] (the template embedded in the GGUF; only its header is read), file:PATH,
hf:REPO[:PATH] (chat_template.jinja, tokenizer-compat/chat_template.jinja or tokenizer_config.json's chat_template),
mistral:REPO (mistral_common with the repo's tekken.json; needs `pip install mistral_common`).
--row KEY takes the served template from harbor_hf/models.yaml (LLAMA_CHAT_TEMPLATE, else the GGUF's own; VLLM_MODEL /
EXL3_MODEL: that repo's; BASALT_MODEL / STRATA_MODEL: BASALT_TEMPLATE / STRATA_TEMPLATE) and the expected value from its REASONING_HISTORY. Exit 1 on a mismatch.

Offline jinja2 is close to, not the same as, the server: llama.cpp has its own Jinja engine and per-template handlers,
vLLM's mistral mode uses mistral_common. The orchestrator's preflight (harbor_hf/run.py) renders through the real server.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from harbor_hf import reasoning_history as rh


def gguf_template(repo: str, quant: str, subdir: str = "", revision: str | None = None) -> str:
    """tokenizer.chat_template of the quant's first GGUF shard, reading the header only."""
    from huggingface_hub import HfApi, HfFileSystem

    files = HfApi().list_repo_files(repo, revision=revision)
    pats = [f for f in files if f.endswith((".gguf", ".gguf_file")) and quant in f and "mmproj" not in f
            and "/MTP/" not in f and (not subdir or f.startswith(subdir + "/"))
            and ("-of-" not in f or "-00001-of-" in f)]
    if not pats:
        raise SystemExit(f"No GGUF for {quant} in {repo}")
    # As scripts/serve_llama.sh: not <model>-<quant>-mtp.gguf, and prefer files where the quant follows a separator (Bonsai's
    # Q2_0 is not its PQ2_0)
    pats = [f for f in pats if not f.endswith("-mtp.gguf")] or pats
    pats = [f for f in pats if re.search(rf"(^|[-./]){re.escape(quant)}($|[-./])", f)] or pats
    path = min(pats)
    with HfFileSystem().open(f"{repo}/{path}" if not revision else f"{repo}@{revision}/{path}", "rb",
                             block_size=8 << 20) as f:
        tmpl = read_gguf_template(f)
    if tmpl is None:
        raise SystemExit(f"{repo}/{path} has no tokenizer.chat_template")
    return tmpl


def read_gguf_template(f) -> str | None:
    """tokenizer.chat_template from a GGUF file object, skipping (seeking past) the other metadata."""
    def rd(fmt):
        n = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, f.read(n))[0]

    def rstr():
        return f.read(rd("Q")).decode("utf-8", "replace")

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t in sizes:
            f.seek(sizes[t], 1)
        elif t == 8:
            f.seek(rd("Q"), 1)
        elif t == 9:
            at, n = rd("I"), rd("Q")
            if at in sizes:
                f.seek(sizes[at] * n, 1)
            else:
                for _ in range(n):
                    skip(at)
        else:
            raise ValueError(f"unknown GGUF value type {t}")

    if f.read(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    rd("I"), rd("Q")  # version, tensor count
    for _ in range(rd("Q")):
        k, t = rstr(), rd("I")
        if k == "tokenizer.chat_template" and t == 8:
            return rstr()
        skip(t)
    return None


def hf_template(repo: str, path: str | None = None) -> str:
    """REPO may end in @REVISION (a pinned commit). PATH may be a folder (ending in "/"), searched like the repo root."""
    from huggingface_hub import HfApi, hf_hub_download

    repo, _, rev = repo.partition("@")
    rev = rev or None
    files = HfApi().list_repo_files(repo, revision=rev)
    folder = path if path and path.endswith("/") else ""
    for p in ([path] if path and not folder else [folder + "chat_template.jinja", folder + "tokenizer-compat/chat_template.jinja"]):
        if p in files:
            return Path(hf_hub_download(repo, p, revision=rev)).read_text()
    if folder + "tokenizer_config.json" in files:
        t = json.loads(Path(hf_hub_download(repo, folder + "tokenizer_config.json", revision=rev)).read_text()).get("chat_template")
        if isinstance(t, list):  # named templates: the default one
            t = next((x["template"] for x in t if x.get("name") == "default"), None)
        if t:
            return t
    raise SystemExit(f"{repo}: no chat template found (a mistral_common model? use mistral:{repo})")


def mistral_prompt(repo: str, effort: str | None) -> str:
    from huggingface_hub import hf_hub_download
    from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
    from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(hf_hub_download(repo, "tekken.json"))
    cid = lambda s: s.replace("call_", "").ljust(9, "0")[:9]
    msgs = []
    for m in rh.messages("reasoning_content"):
        if m["role"] == "system":
            msgs.append(SystemMessage(content=m["content"]))
        elif m["role"] == "user":
            msgs.append(UserMessage(content=m["content"]))
        elif m["role"] == "tool":
            msgs.append(ToolMessage(content=m["content"], tool_call_id=cid(m["tool_call_id"])))
        else:
            chunks = [ThinkChunk(thinking=m["reasoning_content"])] + ([TextChunk(text=m["content"])] if m["content"] else [])
            calls = [ToolCall(id=cid(t["id"]), function=FunctionCall(name=t["function"]["name"],
                                                                      arguments=t["function"]["arguments"]))
                     for t in m.get("tool_calls", [])]
            msgs.append(AssistantMessage(content=chunks, tool_calls=calls or None))
    kw = {"reasoning_effort": effort} if effort and "reasoning_effort" in ChatCompletionRequest.model_fields else {}
    req = ChatCompletionRequest(messages=msgs, tools=[Tool(function=Function(**t["function"])) for t in rh.TOOLS], **kw)
    return tok.encode_chat_completion(req).text


def template_of(source: str) -> str | None:
    """The Jinja template text of a source spec (None for mistral:, which has none)."""
    kind, _, rest = source.partition(":")
    if kind == "mistral":
        return None
    if kind == "gguf":
        parts = rest.split(":")
        return gguf_template(parts[0], parts[1], parts[2] if len(parts) > 2 else "")
    if kind == "file":
        return (REPO_ROOT / rest if not Path(rest).is_absolute() else Path(rest)).read_text()
    if kind == "hf":
        repo, _, path = rest.partition(":")
        return hf_template(repo, path or None)
    raise SystemExit(f"unknown source {source!r} (gguf:, file:, hf:, mistral:)")


def render(source: str, tmpl: str | None, field: str, kwargs: dict) -> str:
    if tmpl is None:
        return mistral_prompt(source.partition(":")[2], kwargs.get("reasoning_effort"))
    return rh.render_offline(tmpl, field, **kwargs)


def row_sources(key: str) -> tuple[str, str | None, dict]:
    from harbor_hf import models

    env = models.load()[key]["env"]
    if env.get("LLAMA_CHAT_TEMPLATE"):
        served = f"file:{env['LLAMA_CHAT_TEMPLATE']}"
    elif env.get("GGUF_REPO"):
        served = f"gguf:{env['GGUF_REPO']}:{env['GGUF_QUANT']}:{env.get('GGUF_SUBDIR', '')}"
    elif env.get("VLLM_MODEL"):
        mistral = "--tokenizer-mode mistral" in env.get("VLLM_ARGS", "")
        served = f"{'mistral' if mistral else 'hf'}:{env['VLLM_MODEL']}"
    elif env.get("MLX_MODEL"):
        # engine: mlx (scripts/mlx/serve_mlx.sh): mlx_lm.server applies the repo's own template at the pinned revision
        served = f"hf:{env['MLX_MODEL']}@{env['MLX_REVISION']}"
    elif env.get("EXL3_MODEL"):
        # scripts/serve_tabby.sh copies EXL3_TEMPLATE in when the quant ships no template; it serves EXL3_SUBDIR (if set)
        # of EXL3_MODEL at EXL3_REVISION (if set)
        src = env["EXL3_MODEL"] + (f"@{env['EXL3_REVISION']}" if env.get("EXL3_REVISION") else "")
        sub = f"{env['EXL3_SUBDIR'].strip('/')}/" if env.get("EXL3_SUBDIR") else None
        try:
            hf_template(src, sub)
            served = f"hf:{src}" + (f":{sub}" if sub else "")
        except SystemExit:
            served = "hf:" + env.get("EXL3_TEMPLATE", "Qwen/Qwen4-35B-A3B:tokenizer-compat/chat_template.jinja")
    elif env.get("BASALT_MODEL"):
        # scripts/serve_basalt.sh: the engine renders the template the pack carries (tokenizer/ of the checkpoint it was
        # converted from); BASALT_TEMPLATE names that source (the job's preflight renders through /apply-template too)
        served = env["BASALT_TEMPLATE"]
    elif env.get("STRATA_MODEL"):
        # scripts/serve_strata.sh: Strata serves the chat_template.jinja of the pack repo's tokenizer/ (SHA-256 pinned in its
        # strata_control/<family>.py); no rendering endpoint, so this offline render is the check
        served = env["STRATA_TEMPLATE"]
    else:
        raise SystemExit(f"{key}: an API row; its provider's template can't be rendered here")
    return served, env.get("REASONING_HISTORY"), env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--row", help="a harbor_hf/models.yaml key")
    ap.add_argument("--gguf", help="REPO:QUANT[:SUBDIR]")
    ap.add_argument("--template-file")
    ap.add_argument("--hf", help="REPO[:PATH], a served HF template")
    ap.add_argument("--official", help="source spec of the official template (hf:REPO, mistral:REPO, ...)")
    ap.add_argument("--expect", choices=rh.VALUES, help="expected retention (default: the official template's)")
    ap.add_argument("--field", default="reasoning_content",
                    help="message field the reasoning is sent in (llama.cpp/TabbyAPI: reasoning_content; vLLM: reasoning)")
    ap.add_argument("--kwargs", default="{}", help="chat template kwargs as JSON, e.g. '{\"reasoning_effort\":\"high\"}'")
    ap.add_argument("--show", action="store_true", help="print the rendered prompts")
    a = ap.parse_args(argv)
    kwargs = json.loads(a.kwargs)
    served, expect = None, a.expect
    if a.row:
        served, row_expect, env = row_sources(a.row)
        expect = expect or row_expect
        if env.get("REASONING_EFFORT") and "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = env["REASONING_EFFORT"]
        if env.get("VLLM_MODEL") and a.field == "reasoning_content":
            a.field = "reasoning+reasoning_content"  # Pi sends `reasoning`; vLLM gives the template both
        if env.get("MLX_MODEL"):
            # mlx_lm.server gets the effort and the preserve kwargs as --chat-template-args (harbor_hf/mlx.py), and the
            # orchestrator's relay (HF_RELAY_MLX) gives each assistant message `reasoning` and `reasoning_content`.
            from harbor_hf import mlx

            kwargs = {**mlx.serve_config(a.row).chat_template_args(), **kwargs}
            if a.field == "reasoning_content":
                a.field = "reasoning+reasoning_content"
    served = served or (f"gguf:{a.gguf}" if a.gguf else f"file:{a.template_file}" if a.template_file
                        else f"hf:{a.hf}" if a.hf else None)
    if not served and not a.official:
        ap.error("give --row, --gguf, --template-file, --hf or --official")
    # Policy: keep earlier reasoning wherever the template can (preserve_thinking or its equivalent). Our serving passes
    # rh.PRESERVE_KWARGS: llama-server by default (--reasoning-preserve), vLLM through scripts/serve_vllm.sh.
    results = {}
    for role, src in (("official", a.official), ("served", served)):
        if not src:
            continue
        tmpl = template_of(src)
        knobs = rh.preserve_kwargs_in(tmpl) if tmpl else []
        variants = [("default", kwargs)] + ([("preserve", {**kwargs, **rh.PRESERVE_KWARGS})] if knobs else [])
        field = a.field if role == "served" else "reasoning_content"
        for name, kw in variants:
            prompt = render(src, tmpl, field, kw)
            got, seen = rh.classify(prompt)
            results[(role, name)] = got
            print(f"{role:8s} {name:8s} {got:9s} {src}  (markers: {', '.join(k for k, v in seen.items() if v) or 'none'})")
            if a.show:
                print(prompt[-2500:] + "\n")
        if knobs:
            print(f"         {role} template reads {', '.join(knobs)}: our serving sets {json.dumps(rh.PRESERVE_KWARGS)}")
    # What actually serves: llama-server and our vLLM serving pass the preserve kwargs; TabbyAPI and mistral pass none.
    no_kwargs = bool(a.row and row_sources(a.row)[2].get("EXL3_MODEL"))  # TabbyAPI: the template's own defaults
    served_value = results.get(("served", "default")) if no_kwargs else \
        results.get(("served", "preserve"), results.get(("served", "default")))
    expect = expect or results.get(("official", "preserve"), results.get(("official", "default")))
    if served_value and expect and served_value != expect:
        print(f"MISMATCH: served template gives {served_value}, expected {expect}")
        return 1
    # MLX rows: mlx_lm.server has no rendering endpoint, so the effort line is checked here (harbor_hf/reasoning_effort.py)
    if a.row and row_sources(a.row)[2].get("MLX_MODEL") and kwargs.get("reasoning_effort"):
        from harbor_hf import reasoning_effort

        ok, seen = reasoning_effort.verdict(render(served, template_of(served), a.field, kwargs), kwargs["reasoning_effort"])
        print(f"effort   {'OK' if ok else 'MISMATCH'}: {seen}")
        if not ok:
            return 1
    if served_value and expect:
        print(f"OK: {served_value} as expected")
    return 0

if __name__ == "__main__":
    sys.exit(main())
