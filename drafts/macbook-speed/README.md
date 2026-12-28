# Estimated MacBook speed (draft, not on the Space)

A draft view for the leaderboard: estimated decode/prefill speed and minutes per DeepSWE task on Apple-silicon
MacBooks, so readers can see how fast each local model would run on a laptop (all our evals run on H200 / RTX PRO 6000).
Everything here is an **estimate, not a measurement**. It is parked until the user decides to publish it.

- `model_facts.csv`: total and active parameters per base model, with sources (model cards, config.json).
- `calibration.md`: published llama.cpp Apple-silicon benchmarks used to fit the model, and its error.
- `estimate_mac.py`: builds `data/mac.json`. Needs a download of the Space files: `LIVE_DIR=<dir> python estimate_mac.py`.
- `join_tokens.py`: rebuilds `data/deepswe_tokens.json` (per-run DeepSWE token counts) from the publish flow's
  `costs*.json` / `tokens.json`: `COSTS_DIR=<dir> LIVE_DIR=<dir> python join_tokens.py`.
- `apply_mac.py <src index.html> <dst index.html>`: inserts the two charts (index vs minutes per task on a MacBook,
  and decode tok/s bars), a tier selector, an "Estimated, not measured" banner and a collapsible methodology note
  into the live page, anchored on exact text; it only adds lines. Upload `index.html` and `data/mac.json` (as `mac.json`).

Open choices before publishing: the Mac tiers (current: M6 32 GB, M5 Pro 48 GB, M5 Max 64/128 GB), what counts as
"fits" (262k context within macOS's default 75% GPU memory limit), the prompt-cache assumption (ideal for sliding-window
models), DeepSWE-only token counts, and whether to show builds that may not run on stock llama.cpp for Metal (NVFP4 GGUFs,
the custom NemoChonk build, Sabi-Noema).

Main finding of the draft: MoE models decode 2.5-3x faster per token on a Mac than dense Muse Glimmer 1.5, but some
write 2-3x more tokens per task, so per task Qwen4 fine-tunes and NemoChonk come out ahead, Qwen4 Q4 only ~15% faster
than Muse Q4, and Inkling 2 Mini slower.
