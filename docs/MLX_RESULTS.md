# MLX on a shared Mac: speed and probe results (2026-12-31)

Can MLX models be evaluated on the shared Apple M3 Ultra Macs at a useful speed? **Yes, with oMLX**: Jundot's Qwen4 oQ4h
passed the probe (34.7 tok/s per request in the slowest case with 4 in flight, 8/8 TB 2.1 tasks scored). mlx-lm is fast
enough for the Qwen4 4-bit build but crashed during agent traffic. Muse 1.5 is too slow at 64k prompts.

Speed and probe numbers only: nothing here is on a board or in the index. How to run it: [MLX.md](MLX.md).

Machine: Apple M3 Ultra, 550 GB unified memory, 32 CPU cores, macOS 27.0.1. Another user's llama.cpp server stayed loaded
throughout; the GPU was idle before each run apart from single-sample spikes.

## Raw speed

Tokens per second per request, 256 generated tokens, no shared prefix. The bar is 20 tok/s decode with 4 in flight.

| Row | Server | Prompt | In flight | First token (s) | Prefill | Decode |
|---|---|---|---|---|---|---|
| `mlx-qwen4-oq4h` | oMLX 0.8.9 | 16k | 1 | 6.1 | 2504 | 101.5 |
| | | 16k | 4 | 19.1 | 1176 | 37.8 |
| | | 64k | 1 | 24.7 | 2466 | 136.5 |
| | | 64k | 4 | 74.6 | 1129 | **34.7, pass** |
| `mlx-qwen4-4bit` | mlx-lm (PR 2141) | 16k | 1 | 6.4 | 2398 | 55.7 |
| | | 16k | 4 | 28.3 | 538 | 39.1 |
| | | 64k | 1 | 25.3 | 2401 | 52.4 |
| | | 64k | 4 | 167.1 | 364 | **34.2, pass** |
| `mlx-muse15-4bit` | mlx-lm 0.32.2 | 16k | 1 | 35.8 | 430 | 31.7 |
| | | 16k | 4 | 142.7 | 108 | 23.2 |
| | | 64k | 1 | 161.1 | 378 | 29.4 |
| | | 64k | 4 | 681.9 | 89 | **18.6, below** |

- With 4 in flight, prefill per request includes the time spent waiting for the other prompts. The first token is a mean.
- oQ4h drafts tokens with the model's MTP head, and the test text (a list of numbers) is very predictable, so its
  single-request decode figures are flattering. In the 8-task probe the median was about 90 tok/s per request (p10 62,
  p90 167) and the median time to first token 0.55 s, thanks to the prefix cache.
- One bench per row, except `mlx-qwen4-4bit`: three benches, 34.2 to 34.4 tok/s at 64k with 4 in flight.

## Probe: 8 TB 2.1 tasks with Pi, 4 in flight

| Row | Scored | Solved | Errors | Wall time |
|---|---|---|---|---|
| `mlx-qwen4-oq4h` | 8/8 | 8/8 | 0 | 0.35 h |
| `mlx-qwen4-4bit` | invalid | - | server crash after ~9 min | - |

`mlx-muse15-4bit` was not probed: it is below the speed bar. In the `mlx-qwen4-4bit` probe the three recorded zeros came
from the crash, not from the model.

## What was checked

| Item | Result |
|---|---|
| 3a. venv, download and server flags on macOS | Works after a fix: `uv` was not on the PATH of a non-interactive SSH session |
| 3b. Muse's mlx-vlm checkpoint in mlx-lm's text-only loader | Works |
| 3c. Qwen4 with the pinned ml-explore/mlx-lm#2141 | Loads and passes the speed test, but crashes in agent use: `[metal::malloc] Resource limit (499000) exceeded`, the Metal limit on live buffers. Not fixed here; oMLX has its own fix |
| 3d. Batching 4 requests | Works. mlx-lm keeps 63 to 73% of the single-request decode speed |
| 3e. Memory | mlx-lm Qwen4 peaked at 73 GB, above the 63 GB assumed (weights + 32 GB): raise `MLX_KV_HEADROOM_GB` to about 45 for it. Its prompt cache stayed near 6 GB of the 32 GB cap. oMLX with oQ4h peaked at 101 GB in the first 2.3 h of the full run, above the 67 GB planned for: book about 130 GB |
| 3f. WebSocket link through the HF sandbox proxy | Works after a fix: it shared port 18445 with the web filter, which cut the agents off from the internet |

## Fixes

- [#420](https://github.com/NielsRogge/harbor-hf-jobs/pull/420) (merged): the PATH, the port clash, options that never
  reached the Mac, detection of other users' servers, a token permission check.
- [#422](https://github.com/NielsRogge/harbor-hf-jobs/pull/422) (merged): the relay sends the HF token only to Hugging Face.
- [#425](https://github.com/NielsRogge/harbor-hf-jobs/pull/425) (merged): stopping a run also stops Harbor.
- [#426](https://github.com/NielsRogge/harbor-hf-jobs/pull/426) (merged): oMLX support and the `mlx-qwen4-oq4h` row; trials
  hit by an mlx-lm crash count as errors, not as 0.

## Hours per full run (oQ4h, 4 in flight)

| Run | Estimate | Basis |
|---|---|---|
| TB 2.1, 89 tasks | about 12 to 15 h | measured: 82 tasks scored in 11.9 h over two bookings; the 7 left include the longest time limit |
| DeepSWE, 113 tasks | about 75 h | the same weights in December: 75.1 h, on oMLX 0.8.6rc2 with another agent (Terminus 2) |
| DeepSWE, the index's 40 tasks | about 27 h | the same, scaled by task count |

The TB 2.1 run has 7 of its 89 tasks left. They probably need 2 to 4 h more with `--resume`, but `build-pov-ray` alone may
take up to 8.3 h (its time limit). There were no server crashes. Sixteen of the 82 scored tasks hit the benchmark's time
limit for the agent, so the Mac's speed may affect scores. The probe's pace (3.9 h for 89 tasks) was far too optimistic:
its tasks are shorter than average.

Pi's DeepSWE pace on the Mac has not been measured.

## oMLX

[oMLX](https://github.com/jundot/omlx) (Apache 2.0) is an Apple Silicon inference server with an OpenAI-compatible API,
continuous batching and a prefix cache. It fits behind `serve_mlx.sh`, which #426 does.

- **Security:** use a current stable release (0.8.9 here); versions before 0.8.6 have known holes.
- **Disk:** its default SSD cache grew to 81 GB in December. The runner keeps the cache in memory instead.
- **NemoChonk-Nano** loads only in oMLX (0.8.7 or later). Candidates: `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`
  (58.5 GB) and a 38.7 GB oQ2h build. Neither was tried.

## Open

- The full TB 2.1 run on `mlx-qwen4-oq4h` needs another booking to finish its last 7 tasks. One of them,
  `qemu-startup`, could not start the relay link on its image's older Python, which is now fixed.
- `mlx-qwen4-4bit` cannot do a full run until mlx-lm's buffer limit is fixed.
- mlx_lm.server is not restarted after such a crash: the rest of the run errors out and needs `--resume`.
- The Mac's disk has about 47 GB free, which limits further downloads.
