"""The model rows of harbor_hf/models.yaml, with each group's shared values filled in.

    from harbor_hf import models
    models.rows("qwen4-q8", "muse15-q4")   # [(key, "KEY=VALUE ..." settings, parts), ...] for a gpu_queue suite
    models.board("qwen4-q8")               # its leaderboard fields ({} if it has none)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PATH = Path(__file__).with_name("models.yaml")
FIELDS = {"env", "board", "parts", "engine"}
# engine: only "mlx" so far (rows served by mlx_lm.server on a Mac, run from outside HF Jobs; harbor_hf/mlx.py, docs/MLX.md).
ENGINES = {"mlx"}
# Expected reasoning retention for an agent conversation with tools, by board base_model: the official template's
# behaviour (scripts/check_template.py --official ...), with preserve_thinking or its equivalent on wherever the template
# has one (policy, 2026-12-24). Rows that don't set REASONING_HISTORY get it from here; harbor_hf/run.py checks it
# against the running server (harbor_hf/reasoning_history.py).
EXPECTED_REASONING = {
    "Qwen4-35B-A3B": "keep",  # Qwen/Qwen4-35B-A3B tokenizer-compat template: preserve_thinking defaults to true
    "Qwen3.8-Flash-Next": "keep",
    "Qwen3.8-27B": "keep",
    "Inkling 2 Mini": "keep",
    "Flint v1.1": "keep",  # RecursiveSI/flint
    "DeepSeek-V4.1-Flash": "keep",  # drop_thinking defaults to true, but any tools in the request disable it
    "Muse-Glimmer-1.5-30B": "keep",
    "NemoChonk-Nano-95B-A7B": "keep",  # mistral_common v15 (tekken.json) writes every turn's [THINK] back
    "GLM-5.4": "keep",  # clear_thinking defaults to false
    "LFM3-1.7B": "keep",  # preserve_thinking defaults to false (last-turn); we serve it with preserve_thinking=true
    "Hy4.1-flash": "keep",  # preserved_thinking defaults to true with tools; we serve it with preserved_thinking=true
    # google/gemma-4-31B-it: last-turn by default; with preserve_thinking=true earlier tool-calling turns keep their reasoning,
    # earlier final answers never do (reasoning_history "tool-turns")
    "Gemma-4-31B": "tool-turns",
    "Gemma-4-26B-A4B": "tool-turns",  # google/gemma-4-26B-A4B-it: the same template behaviour as the 31B
    "Mistral-5-Flash-Preview": "keep",  # mistral_common (tekken.json) writes every turn's [THINK] back, as NemoChonk-Nano
    # Space requests of 2026-12-31 (models.yaml ornith15-q4km, minicpm5-q4km, sparkx26-q4km, ling3t-q6k): each official
    # template keeps every earlier turn's reasoning (check_template --official hf:ornith-ai/Ornith-1.5-35B-A3B,
    # hf:openbmb/MiniCPM5-15B-A2.5B, hf:XHToken/Spark-X2.6-4B, hf:inclusionAI/Ling-3.0-tiny)
    "Qwen3.6-35B-A3B": "keep",  # Ornith-1.5-35B-A3B's template (its only row on our boards)
    "MiniCPM5-15B-A2.5B": "keep",
    "Spark-X2.6-4B": "keep",
    "Ling-3.0-tiny": "keep",  # preserved_thinking set to true in the template
    "Nemotron-Labs-Cascade-3-30B-A3B": "keep",  # truncate_history_thinking defaults to false (the card: "send the earlier reasoning back")
    "GLM-5.3-Flash": "keep",  # clear_thinking defaults to false, as GLM-5.4
}

BOARD_FIELDS = {"name", "label", "org", "family", "base_model", "quant", "precision", "deepswe_name", "deepswe_pi", "repo",
                "licence"}


class _Loader(yaml.SafeLoader):
    """Refuses a repeated key: plain YAML keeps the last one and drops the other without a word."""

    def construct_mapping(self, node, deep=False):
        keys = [k.value for k, _ in node.value]
        twice = {k for k in keys if keys.count(k) > 1}
        if twice:
            raise ValueError(f"repeated in models.yaml{node.start_mark}: {', '.join(sorted(twice))}")
        return super().construct_mapping(node, deep)


def _env(key: str, env: dict) -> dict[str, str]:
    for k, v in env.items():
        # YAML reads an unquoted true or 0.10 as something other than the text we'd pass on; integers are safe.
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise ValueError(f"models.yaml: quote {k} of {key} ({v!r})")
        if "|" in str(v):
            raise ValueError(f"models.yaml: {k} of {key} has a '|'; write a space")
    return {k: str(v) for k, v in env.items()}


def parse(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for group in yaml.load(text, _Loader):
        shared = {k: v for k, v in group.items() if k != "rows"}
        for key, row in group["rows"].items():
            row = row or {}
            if key in out:
                raise ValueError(f"models.yaml: {key} is there twice")
            if unknown := (set(shared) | set(row)) - FIELDS:
                raise ValueError(f"models.yaml: unknown field(s) of {key}: {sorted(unknown)}")
            board = {**shared.get("board", {}), **row.get("board", {})}
            if unknown := set(board) - BOARD_FIELDS:
                raise ValueError(f"models.yaml: unknown board field(s) of {key}: {sorted(unknown)}")
            env = _env(key, {**shared.get("env", {}), **row.get("env", {})})
            # The official template's reasoning retention, checked before the run (harbor_hf/reasoning_history.py).
            if "REASONING_HISTORY" not in env and "MODEL_ID" not in env and board.get("base_model") in EXPECTED_REASONING:
                env["REASONING_HISTORY"] = EXPECTED_REASONING[board["base_model"]]
            engine = row.get("engine", shared.get("engine"))
            if engine is not None and engine not in ENGINES:
                raise ValueError(f"models.yaml: unknown engine of {key}: {engine!r}")
            out[key] = {"env": env, "board": board,
                        "parts": row.get("parts", shared.get("parts", 1))}
            if engine:
                out[key]["engine"] = engine
    return out


@lru_cache(maxsize=1)
def load() -> dict[str, dict]:
    return parse(PATH.read_text())


def rows(*keys: str) -> list[tuple[str, str, int]]:
    """gpu_queue rows in the given order. In the settings string "|" stands for a space within a value."""
    m = load()
    return [(k, " ".join(f"{n}={v.replace(' ', '|')}" for n, v in m[k]["env"].items()), m[k]["parts"]) for k in keys]


def board(key: str) -> dict:
    return load().get(key, {}).get("board", {})


def repo(env: dict) -> str | None:
    """The Hub repo a run served, from its env."""
    return next((env[k] for k in ("GGUF_REPO", "VLLM_MODEL", "EXL3_MODEL", "MLX_MODEL", "MODEL_ID", "FERMION_REPO", "BASALT_MODEL", "STRATA_MODEL") if env.get(k)), None)
