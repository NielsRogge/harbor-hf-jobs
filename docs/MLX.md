# MLX models on a shared Mac (experimental)

Run our Pi evals against a model served with [mlx-lm](https://github.com/ml-explore/mlx-lm), or with
[oMLX](https://github.com/jundot/omlx) for the checkpoints only it loads, on one of HF's shared Apple
M3 Ultra Macs, driven from your own machine on the same tailnet (a VPS). Added 2026-12-31; results: [MLX_RESULTS.md](MLX_RESULTS.md). The MLX rows
in `harbor_hf/models.yaml` (`engine: mlx`) are off every board, index and queue suite: putting them on a board is a
later decision.

## Who talks to whom

```
 your VPS (on the tailnet)                                       shared Mac (on the tailnet)
 ┌──────────────────────────────────────────────┐   SSH (key)   ┌──────────────────────────────┐
 │ harbor_hf.mlx_run                            │──────────────▶│ scripts/mlx/serve_mlx.sh     │
 │  ├ ssh -L 127.0.0.1:18080 → Mac 127.0.0.1:18080 ═══════════▶│ mlx_lm.server on 127.0.0.1   │
 │  ├ harbor_hf.run (Harbor orchestrator)       │               └──────────────────────────────┘
 │  │   └ per trial: relay.py on 127.0.0.1:<p>  │
 │  │        upstream = the SSH forward          │   HTTPS (HF token)  ┌──────────────────────────┐
 │  │   └ WebSocket INTO the sandbox ────────────┼────────────────────▶│ HF Jobs sandbox (a task) │
 │  │        through its authenticated proxy    │                     │ Pi → 127.0.0.1:18444     │
 │  └ uploads traces ─────────▶ private         │                     │   → ws_link_server.py    │
 │                             OpenEvals/...    │                     └──────────────────────────┘
 └──────────────────────────────────────────────┘
```

- **Pi runs inside the HF sandbox** (as on the boards), and its requests leave through a loopback relay. A sandbox is an
  HF Job: it cannot reach a tailnet-only Mac. So with `HF_JOBS_RELAY_SIDE=orchestrator` the relay runs on the VPS, and
  the sandbox's end (`harbor_hf/ws_link_server.py`, stdlib) is reached by a WebSocket that **the VPS opens into the
  sandbox** through the sandbox's own authenticated proxy (`Sandbox.proxy_url_for`: HF token + sandbox token, plus a
  per-trial key). Nothing in the sandbox dials out, so the task's network policy is unchanged.
- **Nothing is exposed to the internet.** The Mac's server listens on its loopback only (`serve_mlx.sh` refuses
  `0.0.0.0`); the VPS reaches it through an SSH port forward over the tailnet. The VPS opens no port either: it only
  makes outbound connections (SSH to the Mac, HTTPS to HF).
- The VPS bills HF Jobs sandboxes to `huggingface` (`HF_BILL_TO=HF_JOBS_NAMESPACE=huggingface`, set by the runner) and
  writes traces only to a **private** `OpenEvals/<benchmark>-harbor-traces` dataset (the runner refuses anything else).
  TB 2.1 sandboxes are CPU sandboxes: no GPU cap is touched.
- The relay copies Pi's `reasoning_effort` into `chat_template_kwargs` (mlx_lm.server ignores the top-level field) and
  gives each earlier assistant message both `reasoning` and `reasoning_content` (`HF_RELAY_MLX=1`). The server also gets
  the effort and the preserve kwargs as `--chat-template-args`. mlx_lm.server has no prompt-rendering endpoint, so the
  runner checks the template offline first (`scripts/check_template.py --row <key>`: earlier reasoning kept, effort line).

No hostname, IP, user name or password goes into this repo: the Mac is named only by `MLX_SSH` in your shell.

## Candidate rows

| Key | Weights | Size | mlx-lm | GGUF twin (same sampling, effort) |
|---|---|---|---|---|
| `mlx-muse15-4bit` | mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit @ 1ede117a | 19.5 GB | 0.32.2 (release) | muse15-q4, xhigh |
| `mlx-qwen4-4bit` | mlx-community/Qwen4-35B-A3B-4bit-text @ a273992c | 31.3 GB | ml-explore/mlx-lm#2141 @ e3ddb0ae | qwen4ud35-q4kxl, xhigh |
| `mlx-qwen4-oq4h` | Jundot/Qwen4-35B-A3B-oQ4h-mtp @ 8c78306c | 35.2 GB | oMLX 0.8.9 (release wheel) | qwen4ud35-q4kxl, xhigh |

**oMLX rows** (`MLX_ENGINE: omlx`) use the same runner, loopback server, SSH forward and WebSocket link. What differs:

- `serve_mlx.sh` installs the release wheel pinned by URL and sha256 in `harbor_hf/mlx.py` (it ships the Metal kernels; a
  source build needs full Xcode), and needs uv.
- Sampling, context window, template kwargs and MTP drafting are the model's settings (`OMLX_MODEL_SETTINGS`, written to
  oMLX's `model_settings.json`), not server flags. `MLX_SAMPLING` is the same flags as on the other rows;
  `OMLX_SETTINGS` in the row adds oMLX's own.
- The checkpoint's tokenizer code runs in the server: oMLX loads it only when its sha256 is one it pins, and the server
  gets no HF token.
- The prefix cache stays in memory (`OMLX_HOT_CACHE_ONLY`, capped by `MLX_PROMPT_CACHE_BYTES`, 32 GB): oMLX's default
  SSD cache can fill the shared Mac's disk.
- With MTP drafting, decode speed depends on how predictable the text is: the microbenchmark's number list flatters it.

NemoChonk-Nano has no row: its MLX builds on the Hub (`mistral_large5` layout) load only in oMLX, not mlx-lm. Pins:
mlx 0.32.5, mlx-lm 0.32.2 (the latest release; Qwen4 support is only in the PR above), huggingface_hub 2.4.0.

## Prerequisites (once)

1. **Tailscale on the VPS.** Check with IT first that a personal VPS on the HF tailnet is OK. Then install Tailscale,
   `sudo tailscale up`, and check you can reach the Mac: `tailscale ping <mac>`.
2. **SSH key auth to the Mac**, and **change the temporary password** on first login:
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/mlx_mac          # on the VPS, if you have no key yet
   ssh-copy-id -i ~/.ssh/mlx_mac.pub <user>@<mac>    # asks for the temporary password once
   ssh <user>@<mac> passwd                          # change it now
   ```
   Put the host in `~/.ssh/config` on the VPS (never in the repo), then `export MLX_SSH=<alias>` in `~/.bashrc`:
   ```
   Host big-mac
     HostName <mac tailnet name>
     User <user>
     IdentityFile ~/.ssh/mlx_mac
   ```
   `ssh big-mac true` must work without a prompt (the runner uses `BatchMode=yes`).
3. **On the Mac**: [uv](https://docs.astral.sh/uv/getting-started/installation/) (preferred), or Python >= 3.11; git
   (Xcode command line tools) for the Qwen4 row's mlx-lm from GitHub; ~60 GB free disk. Everything lands in
   `~/mlx-evals` (venvs, models, logs).
4. **On the VPS**: this repo and its environment, and an HF token with `job.write` on `huggingface` and write access to
   OpenEvals (a fine-grained token is checked before anything starts on the Mac):
   ```bash
   git clone <this repository> harbor-hf-jobs && cd harbor-hf-jobs
   uv sync --locked --python 3.12
   hf auth login        # or export HF_TOKEN=... (needed when the VPS's own login lacks these permissions)
   ```

## Book a Mac

The Macs are shared: say in **#big-mac-ultras** which Mac, roughly how long and how much memory before you start, e.g.
"Using <mac> for an MLX eval from ~14:00 to ~20:00 UTC, about 60 GB unified memory, server on its loopback; I'll post
when done." Check nobody else is on it: `ssh $MLX_SSH 'bash ~/mlx-evals/serve_mlx.sh status'` (after a first run) and
`ssh $MLX_SSH 'vm_stat; top -l 1 -o mem -n 5'`. `serve_mlx.sh` refuses to start when free memory is short or another
model server is running (after agreeing with its owner, `MLX_ALLOW_OTHERS=1` starts next to it and keeps the memory
check; `MLX_FORCE=1` skips both). Post again when you are done.

## Probe first (speed + 8 TB 2.1 tasks)

```bash
cd harbor-hf-jobs && git pull && git checkout --detach origin/main
export MLX_SSH=big-mac
# 1. Raw throughput only (no sandboxes): prefill and decode tok/s per request at 1 and 4 in flight, 16k / 64k prompts
scripts/mlx/speed_probe.sh mlx-qwen4-4bit --bench-only
# 2. The full probe of .claude/skills/verify/RULES.md: the same, then the 8 TB 2.1 probe tasks with Pi, 4 in flight
scripts/mlx/speed_probe.sh mlx-qwen4-4bit
```

The first start creates the venv and downloads the weights (minutes). Output: a table and
`~/.cache/harbor-mlx/probes/probe-<row>-<time>.json` (`bench`: per context and concurrency, `ttft_s_mean`,
`prefill_tok_s_per_request`, `decode_tok_s_per_request`, `decode_tok_s_aggregate`; `tb21_8`: scored / solved / errors /
wall hours; `checks`). The rule for a new engine: **>= ~20 tok/s per request with 4 in flight**, no empty or unparsed
replies, a sane score. The numbers compare directly with the GPU probes' `BENCH` lines (same contexts, concurrency and
256 generated tokens), with two differences: prefill is reported separately here, and the prompt asks for a long list
instead of banning the end-of-sequence token (mlx_lm.server cannot), so a reply can end early (see `completion_tokens`).

## Full run

```bash
scripts/mlx/run_mlx_eval.sh mlx-qwen4-4bit tb21                 # all TB 2.1 tasks, 1 attempt, Pi, 4 in flight
scripts/mlx/run_mlx_eval.sh mlx-qwen4-4bit tb21 --tasks a,b,c   # a subset
scripts/mlx/run_mlx_eval.sh mlx-qwen4-4bit tb21 --resume        # after a stop: only tasks without a reward
scripts/mlx/run_mlx_eval.sh mlx-qwen4-4bit deepswe              # DeepSWE (all 113 tasks, as in the index)
```

Run it inside `tmux` so it survives your SSH session to the VPS. Settings follow the rows' Pi suites: TB 2.1 at the
pinned revision, `TIMEOUT_MULTIPLIER=2.5`, `N_CONCURRENT=4`, the row's effort. The run uses this checkout's commit
(`GIT_REF`, if set, must equal `HEAD`; tracked files must be clean).

## AutomationBench

```bash
scripts/mlx/run_mlx_eval.sh mlx-qwen4-oq4h ab --limit 1   # a short test: 1 task per domain (6), in its own folder
scripts/mlx/run_mlx_eval.sh mlx-qwen4-oq4h ab             # the index's 300 tasks, 1 attempt
scripts/mlx/run_mlx_eval.sh mlx-qwen4-oq4h ab --resume    # after a stop: the tasks that did not finish
```

- **Same terms as the GPU runs** (`evals/api/local.py`, `AGENT=pi`): the same 300 tasks, Pi version, 50-step cap and 65,536
  output tokens per call. Six tasks are in flight, one per domain, on the row's 4 server slots, as on a 4-slot GPU row.
- **No sandboxes.** Pi runs on the VPS and has only the benchmark's own simulated tools: no shell and no file access. It
  talks to one `relay.py` on the VPS's loopback, which keeps the HF token from reaching the Mac. Pi is installed
  privately in `~/.cache/harbor-mlx/`; the VPS needs `npm`, `git` and `uv`.
- **Results**: `OpenEvals/automationbench-local-results` (private), folder `ab-pi-mac-<row>`. A domain is uploaded once its 50
  tasks are done. The domains run side by side, so a stopped run may have uploaded nothing.
- **Resume**: finished tasks are kept in `~/.cache/harbor-mlx/automationbench/` and not run again, so resume on the same
  machine. That folder holds benchmark data: never commit or publish it. An interrupted task starts over.
- No index or board script reads `ab-pi-mac-*`: putting an MLX row on a board is the user's decision.

## Stop and clean up

- **Ctrl-C** (or `kill <pid>`, or closing the tmux session): the runner stops Harbor, which stops its sandboxes, cancels
  any sandbox still labelled `harbor-run=<job>`, closes the port forward and stops the server.
- From another shell: `scripts/mlx/run_mlx_eval.sh stop` (same cleanup) and `scripts/mlx/run_mlx_eval.sh status`.
- If the VPS itself died: the server stops on its own after 45 minutes without requests (`MLX_IDLE_MINUTES`) and after
  30 hours in any case (`MLX_MAX_HOURS`); sandboxes stop at their idle timeout. To clean up at once:
  `ssh $MLX_SSH 'bash ~/mlx-evals/serve_mlx.sh stop'` and cancel the run's sandboxes in
  `hf jobs ps --namespace huggingface` (label `harbor-run=<job>`).
- Free the Mac's disk when you are done with a model: `ssh $MLX_SSH 'bash ~/mlx-evals/serve_mlx.sh clean'`.
  Remove everything with `ssh $MLX_SSH 'rm -rf ~/mlx-evals'` (stop the server first).

## Where results land

- Traces and per-task results as trials finish: `OpenEvals/terminal-bench-harbor-traces` (or
  `OpenEvals/deep-swe-harbor-traces`), `traces/<job>/` and `results/<job>.json`; the run archive `runs/<job>.tar.gz` at
  the end. Private datasets only. Job names are `<profile prefix>-<row>-<time>-<rand>` (probes: `<row>-probe`).
- On the VPS: the Harbor job dir `jobs/<job>/`, the run records for `--resume` in `~/.cache/harbor-mlx/runs/`, probe JSONs
  in `~/.cache/harbor-mlx/probes/`.
- Score: `python -m harbor_hf.scoring --benchmark terminal-bench-2-1 <job> [<resumed job> ...]` (the runner prints it).
- On the Mac: `~/mlx-evals/logs/server.log` (requests, prompt-processing progress, versions and flags of every start).

## How long it takes

Estimate from the probe, which runs 8 tasks at the same concurrency:

- **From the TB part**: full TB 2.1 hours ~ `probe wall hours / 8 x 89` (the JSON's `full_tb21_hours_estimate`). The
  probe tasks are mostly short, so take it as a lower bound.
- **From tokens**: hours ~ output tokens of a comparable GPU run / (`decode_tok_s_aggregate` at 4 in flight x 3600),
  plus prefill time (prompt tokens not served from the prompt cache / prefill tok/s). A whole TB 2.1 run of a Qwen4 GGUF
  row is in its `results/<job>.json` and run archive.

At ~20 tok/s per request x 4 in flight (~80 tok/s in all), every 10 M output tokens take ~35 hours: a full TB 2.1 run is
likely a day or more, so plan the Mac booking accordingly and use `--resume` across bookings.

## Known limits

- **Concurrency**: mlx_lm.server (0.32.2 and the PR) batches requests (continuous batching, `--decode-concurrency`,
  `--prompt-concurrency`) only when there is no draft model, no `--kv-bits`, no `seed` in the request, no images, and
  every cache layer of the model can merge. Both rows qualify (Muse: KV + rotating KV caches; Qwen4: KV + array caches),
  so 4 in flight are decoded together; anything that breaks those conditions serializes them (4 in flight then means
  ~1/4 of the speed per request). Long prompts are prefilled in steps of `--prefill-step-size` (2048).
- **mlx_lm.server can crash under agent traffic** (Qwen4 row, 2026-12-31, after 9 minutes of the 8-task probe): `[metal::malloc]
  Resource limit (499000) exceeded`, the Metal limit on live buffers, not memory. Every later request gets a 404
  "generation thread died"; those trials now end as errored instead of scoring 0. oMLX has a fix for this limit on
  hybrid models.
- **Prompt cache**: an LRU of `MLX_PROMPT_CACHE_SIZE` (8) caches, capped at `MLX_PROMPT_CACHE_BYTES` (32 GB). Pi resends
  the whole conversation each turn, so cache hits matter for prefill time.
- **Memory**: weights (19.5 / 31.3 GB) + KV caches + the prompt cache. `serve_mlx.sh` wants weights + 32 GB free before
  loading (`MLX_KV_HEADROOM_GB`). Pi's window is 262,144 tokens as on the GPU rows, and mlx-lm sets no context limit of
  its own, so 4 long conversations can grow past that headroom; lower `MLX_PROMPT_CACHE_BYTES` or `PI_CONTEXT_WINDOW`
  if the Mac is shared tightly (a different window is a different setting from the GPU rows: note it with the results).
- **Disk**: ~20 GB free on top of each model, checked before the download.
- `MLX_HOST` other than 127.0.0.1 (a tailnet address) works but is not needed: keep the default.

## Driving it with Claude Code on the VPS

```bash
curl -fsSL https://claude.ai/install.sh | bash     # or: npm install -g @anthropic-ai/claude-code
tmux new -s mlx
cd harbor-hf-jobs && claude
```

Then ask, for example: "Read docs/MLX.md. Run the MLX probe for mlx-qwen4-4bit with MLX_SSH=big-mac (bench only first),
then the full probe, and summarize the JSON." The repo's `CLAUDE.md` / `AGENTS.md` apply there too. Keep `MLX_SSH`, host
names and anything from Slack out of commits: the repo is public.

## Not verified yet (no Mac here)

Everything that needs a Mac or a live sandbox: the venv and download on macOS, the server flags as given, Muse's
mlx-vlm-made checkpoint loading in mlx-lm's text-only `muse_glimmer`, the Qwen4 PR loading the checkpoint, batching at 4
in flight, the memory numbers, and the WebSocket through a real HF sandbox proxy. The relay link, the relay's MLX
request changes, the probe JSON and the `vm_stat` parsing are tested on loopback in `tests/test_mlx.py`. Run
`--bench-only` first, then the probe, before anything long.
