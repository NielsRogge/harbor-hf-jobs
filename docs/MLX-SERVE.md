# Apple Silicon / MLX runner: mlx-serve

`scripts/serve_mlx.sh` serves an MLX pack with [mlx-serve](https://github.com/ddalcu/mlx-serve)
on an Apple Silicon Mac and runs a benchmark profile against it — the counterpart of
`scripts/serve_llama.sh` (GGUF on HF Jobs CUDA) and the sibling of `scripts/serve_omlx.sh`
(oMLX on a Mac, PR #16). Harbor and the model run on the Mac; the sandboxes stay remote as
HF Jobs; the agent calls the server on `127.0.0.1`. This is how Apple Silicon / MLX rows get
on the Local LLM Leaderboard.

```sh
MLX_MODEL=joshuaswarren/SelfForge-30B-Dense/mlx-4bit BENCHMARK=deep-swe \
  bash scripts/serve_mlx.sh
```

## Why mlx-serve

mlx-serve speaks the OpenAI wire natively (`/v1/chat/completions`, tools, streaming), reports
`GET /health` with real readiness semantics (503 `loading` / `warming` until the model serves
at full speed), lists each model's served context on `GET /v1/models`, and plans its own
memory against `--gpu-ceiling-gib`. It loads MLX packs exactly as they ship — 4-bit and
NVFP4 packs stay at their stored width — so a row's memory figure is the pack's, not a
de-quantized fantasy.

## The exact min_unified_gb memory contract

`scripts/mlx_memory.py` is the MLX counterpart of `scripts/gguf_memory.py`, with the same
discipline: read the real tensor widths (out of the safetensors headers), not a model card.

- `weights` — every safetensors tensor at its stored dtype, exactly as packed;
- `kv` — the KV cache at `MLX_CTX`, full-attention layers only; layers behind a sliding
  window cap at the window (the SelfForge-30B-Dense shape: 13 full + 39 sliding layers at
  window 2048 stop growing past 2048 tokens of cache). Patterns understood: an explicit
  full-layer list, a `sliding_window_pattern` string ("LLSSS"), or the Gemma convention
  (layer 0 full, the rest sliding);
- `overhead` — compute buffers and Metal context (default 4 GB, measured on M5 Max /
  M3 Ultra serves);
- `min unified` = the sum. This is the number a leaderboard row should quote as its memory
  bound, and what the run log carries as `MLX_MIN_UNIFIED_GB=`.

macOS gives the GPU about 75% of RAM by default (the wired limit), so a Mac needs about a
third more RAM than `min unified`. The wrapper gates on exactly that and **refuses to
start** a serve that does not fit — an over-subscribed serve swaps, and swapped rows lie.
`MLX_ALLOW_OVERSIZE=1` overrides, on the record. `plan <repo>` reads sizes and config.json
from the Hub for pre-download planning; `measure <dir> --check` is the gate serve_mlx.sh runs.

## EMPTY_NUDGE verification

Self-served models sometimes end a turn with reasoning only — no text, no tool call. The
Pi harness ends the run there, and `harbor_hf/pi_agent.py` continues such a session with
`EMPTY_NUDGE`, up to `PI_EMPTY_NUDGES` (3) times. Before a run spends a Mac-day on rows,
`scripts/probe_mlx_nudge.py` verifies both sides of that contract:

- `live` (run by serve_mlx.sh before the bench): `/health` is really ready, the served model
  is listed with enough context, and tool calls plus streaming completions work — the
  surfaces an empty-turn nudge leans on. It prints `MLX_SERVED_MODEL_ID=`, so `MODEL_ID` is
  pinned to what the server actually reports rather than an assumed alias. A failure aborts
  the run before it starts.
- `verify` (run against the session log after the bench): counts assistant turns that ended
  empty, confirms each was nudged back to work, and flags trials that burned the whole
  budget and still ended empty — exactly the trials `scripts/ple_rerun_empty.py` replaces.
  A session that ends empty with budget unspent is a harness bug and also fails.

`MLX_SKIP_NUDGE_PROBE=1` skips both; leaderboard runs should not.

## Env

| var | default | meaning |
|---|---|---|
| `MLX_MODEL` | — | local dir or `org/repo` of the MLX pack (required) |
| `MLX_REVISION` | repo head | pin + record (`model_revision` in results/<job>.json, like GGUF runs) |
| `MLX_CTX` | 262144 | context tokens, as the llama.cpp rows use |
| `MLX_PORT` | 11234 | mlx-serve's own default port |
| `MLX_GPU_CEILING_GIB` | unset | plan as a smaller Mac (`--gpu-ceiling-gib`) |
| `MLX_ALLOW_OVERSIZE` | 0 | start past the wired limit (refused otherwise) |
| `MLX_MAX_RESTARTS` | 20 | supervisor restarts after a healthy start, as serve_llama.sh |
| `MLX_SERVE_BIN` / `MLX_SERVE_ARGS` | `mlx-serve` / — | binary and extra flags (`--memory-preset m5-256`, ...) |
| `MLX_SKIP_NUDGE_PROBE` | 0 | skip the EMPTY_NUDGE verification (not for leaderboard runs) |

## What this is not

- Not the oMLX runner: oMLX quants (Jundot's trellis `oQh` family) run through
  `scripts/serve_omlx.sh` (PR #16); this runner is for MLX-format packs — mlx-community
  conversions, SelfForge `mlx-4bit/`, NVFP4 packs — through mlx-serve. Both write rows to
  the same leaderboard through the same harness and traces.
- Not a GPU-job runner: nothing here launches HF Jobs GPU work; it runs on the Mac only.
