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
FIELDS = {"env", "board", "parts"}
BOARD_FIELDS = {"name", "label", "org", "family", "base_model", "quant", "precision", "deepswe_name", "deepswe_pi"}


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
            out[key] = {"env": _env(key, {**shared.get("env", {}), **row.get("env", {})}), "board": board,
                        "parts": row.get("parts", shared.get("parts", 1))}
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
    return next((env[k] for k in ("GGUF_REPO", "VLLM_MODEL", "EXL3_MODEL", "MODEL_ID", "FERMION_REPO") if env.get(k)), None)
