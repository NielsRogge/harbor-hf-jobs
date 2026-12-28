# Estimated MacBook speed: calibration (DRAFT, 2026-12-28)

Estimates, not measurements. Built by `estimate_mac.py` (this folder) into `draft/mac.json`.

## Chips (official Apple specs)

Source: Apple, MacBook Pro technical specifications, https://www.apple.com/macbook-pro/specs/ (read 2026-12-28).

| Tier | Chip | Memory bandwidth | Unified memory | Usable by the GPU (75%, see below) |
|---|---|---|---|---|
| M6, 32 GB | M6, 12-core GPU | 170 GB/s (24/32 GB configs) | 32 GB | 25.8 GB |
| M5 Pro, 48 GB | M5 Pro, 20-core GPU | 307 GB/s | 48 GB | 38.7 GB |
| M5 Max, 64 GB | M5 Max, 40-core GPU | 614 GB/s | 64 GB | 51.5 GB |
| M5 Max, 128 GB | M5 Max, 40-core GPU | 614 GB/s | 128 GB | 103.1 GB |

The current MacBook Pro line-up is M6 / M5 Pro / M5 Max (the M4 generation the brief mentions is no longer sold; M4 Max 40-core
is 546 GB/s, so its decode estimates would be about 0.89x the M5 Max ones).

Apple publishes no GPU FLOP/s figure, so prefill compute per chip is taken from llama.cpp's own Apple-silicon benchmark
(Llama-2-7B Q4_0 pp512, same llama.cpp build c1d0e7a for all three chips): M6 988.93, M5 Pro 20c 1620.64, M5 Max 40c 3219.99 tok/s
(https://github.com/ggml-org/llama.cpp/discussions/4167). F_chip = pp512 x 2 x 6.74e9 FLOP/s.

GPU memory limit: macOS caps Metal's working set (recommendedMaxWorkingSetSize) at about 75% of RAM by default; llama.cpp logs
51,539.61 MB on a 64 GB Mac (https://developer.apple.com/forums/thread/732035, https://medium.com/@michael.hannecke/tuning-llama-cpp-on-apple-silicon-843f37a6c3dc).
It can be raised with `sudo sysctl iogpu.wired_limit_mb=...`. A row "fits" a tier when its minimum memory as the page computes it for
llama.cpp (weights on the GPU + KV cache for one request at 262,144 tokens + 1.5 GB buffers, embedding/n-gram tables read from SSD)
is at most that 75%.

## Calibration data points (published llama.cpp runs on Apple silicon)

1. **llama.cpp discussion #4167, "Performance of llama.cpp on Apple Silicon M-series"**, https://github.com/ggml-org/llama.cpp/discussions/4167 .
   Llama-2-7B (ggml-org/Llama-2-7B-GGUF: Q4_0 3.79 GB, Q8_0 7.16 GB, F16 13.48 GB), `llama-bench` pp512 / tg128, build c1d0e7a (M5 Pro 16c row: 60081bb).
   M5 Max 40c: F16 37.11 / Q8_0 72.42 / Q4_0 119.92 tok/s tg; M5 Pro 20c: 21.55 / 38.92 / 66.33; M6: Q4_0 35.74. Dense model.
2. **bluehawana, "qwen4-35b-a3b-m5max-eval"**, https://github.com/bluehawana/qwen4-35b-a3b-m5max-eval . MacBook Pro M5 Max 40c, 128 GB,
   llama.cpp c59af87 (Metal), MTP off, median of 3. **Qwen4-35B-A3B UD-Q4_K_XL (36.2 GB, the same GGUF as our qwen4-q4 row)**: decode
   87.9 / 85.2 / 78.8 / 62.1 tok/s and prefill 1557 / 1842 / 1603 / 1325 tok/s at 0.5k / 4k / 32k / 131k prompt tokens.
   **Qwen3.8-27B Q4_K_M (16.8 GB, dense)**: decode 28.5 / 26.9 / 21.2, prefill 429 / 595 / 478 at 0.5k / 4k / 32k.
3. **lilting.ch, "Testing Qwen4-35B-A3B on EVO-X2 and M1 Max"**, https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test . M1 Max
   (400 GB/s), 64 GB, llama.cpp b12973. `llama-bench`: Q8_0 (55.32 GiB) tg128 41.86, pp512 667.99; Q4_K_M (33.53 GiB) tg128 49.98, pp512
   613.99. `llama-server`, Q8_0: 39.8 / 37.8 / 35.3 tok/s decode and 612.7 / 597.1 / 572.5 prefill at 21k / 52k / 99k prompt tokens.
   Held out (not used in the fit).

Points looked at and not used: oMLX / MLX community numbers (a different engine), a Splash + DFlash run on an M5 Pro (speculative
decoding, Wccftech 2026-12-09), llmcheck.net (mostly its own estimates), an M2 Ultra Qwen3.6-35B-A3B run (dev.to; file size not given).

## Model

- Active bytes per token **A** (GB), from the row's own GGUF: non-expert tensors + routed-expert tensors (`*_exps`, results.json
  `experts_gb`) x k/E from config.json; non-expert = min. VRAM at 262k - KV cache at 262k - 1.5 GB buffers. Token-embedding and n-gram
  tables are lookups and are left out (except LFM3, whose tied output layer reads its embedding table every token). Looped models x
  their loop factor (Inkling 2 Mini 5.4/3.4 from its card, Nanbeige 1.855, Sabi-Noema 1.48; see model_facts.csv). Dense rows: A = all weights.
- KV-cache bytes **K(c)** at context c: the page's KV_SPLIT (lin x c/262144 + fix, f16).
- **Decode** time per token: A / (eta_cls x BW) + beta_att x K(c) / BW.
- **Prefill** time per token: 2 x N_prefill / (F_chip x etap_cls) + betap_att x K(c) / BW (N_prefill: active parameters from the card;
  DeepSeek-V4.1-Flash 8B at prefill per its card; looped models their effective count).
- **Minutes per DeepSWE task** = (new input tokens x prefill time + output tokens x decode time) / 60 at the run's mean context
  c = input tokens / LLM calls (decode at c + half a turn's output). Measured per run from our DeepSWE traces (Harbor result.json
  n_input_tokens / n_cache_tokens / n_output_tokens, trajectory steps). **Prompt-cache assumption:** each turn reuses the previous turn's
  prefix, so only new tokens are prefilled: our llama.cpp run's own uncached count where >= 97% of its input was cached (most rows,
  ~1% uncached), else 1.18% of its input tokens (the median of those runs). Inkling 2 Mini and Flint runs measured 75-95% cached on
  our servers (their sliding-window layers defeat llama.cpp's prompt cache unless --swa-full), so this flatters them slightly.
- One agent at a time (no parallel slots), no speculative decoding (MTP / DFlash), tool-execution time not included.
- Fitted values: eta_dense 0.759, eta_moe 0.446 (MoE layers run at ~60% of the dense bandwidth efficiency in llama.cpp's Metal backend:
  routing and many small expert matmuls); beta_full 3.29 (full attention reads its KV cache ~3.3x slower than weights), beta_sparse 1.04
  (Qwen4's sparse attention, applied to the sparse-attention models: Qwen4, Qwen3.8-Flash-Next, NemoChonk, DeepSeek-V4.1-Flash);
  etap_dense 0.777, etap_moe 0.262; betap_full 0.126, betap_sparse 0.048.
  eta: geometric mean of the M5 Max short-context points of each class; beta and betap: the shortest-to-longest slope of each sweep in
  source 2 (prefill from 4k up: llama-bench pp at 512 tokens runs below the kernels' efficient batch); etap: the 4k points.

## Validation: estimate vs reported

"fit" points were used to set the constants (some are exact by construction: 4k prefill, sweep end-points); "check" points were not.

| src | chip | point | use | decode reported | est. | err % | prefill reported | est. | err % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | M5 Max | Llama-2-7B F16 | fit | 37.11 | 35.3 | -4.9 |  |  |  |
| 1 | M5 Max | Llama-2-7B Q8_0 | fit | 72.42 | 66.4 | -8.3 |  |  |  |
| 1 | M5 Max | Llama-2-7B Q4_0 | fit | 119.92 | 125.4 | 4.6 |  |  |  |
| 1 | M5 Pro | Llama-2-7B F16 | check | 21.55 | 17.6 | -18.1 |  |  |  |
| 1 | M5 Pro | Llama-2-7B Q8_0 | check | 38.92 | 33.2 | -14.7 |  |  |  |
| 1 | M5 Pro | Llama-2-7B Q4_0 | check | 66.33 | 62.7 | -5.5 |  |  |  |
| 1 | M6 | Llama-2-7B Q4_0 | check | 35.74 | 34.7 | -2.9 |  |  |  |
| 2 | M5 Max | Qwen4-35B-A3B UD-Q4_K_XL @0.5k | fit | 87.9 | 85.2 | -3.1 | 1557 | 1863 | 19.6 |
| 2 | M5 Max | Qwen4-35B-A3B UD-Q4_K_XL @4k | fit | 85.2 | 84.2 | -1.1 | 1842 | 1842 | 0.0 |
| 2 | M5 Max | Qwen4-35B-A3B UD-Q4_K_XL @32k | fit | 78.8 | 77.5 | -1.7 | 1603 | 1693 | 5.6 |
| 2 | M5 Max | Qwen4-35B-A3B UD-Q4_K_XL @128k | fit | 62.1 | 60.7 | -2.2 | 1325 | 1325 | 0.0 |
| 2 | M5 Max | Qwen3.8-27B Q4_K_M @0.5k | fit | 28.5 | 28.4 | -0.4 | 429 | 614 | 43.1 |
| 2 | M5 Max | Qwen3.8-27B Q4_K_M @4k | fit | 26.9 | 27.4 | 1.7 | 595 | 595 | 0.0 |
| 2 | M5 Max | Qwen3.8-27B Q4_K_M @32k | fit | 21.2 | 21.1 | -0.3 | 478 | 478 | 0.0 |
| 3 | M1 Max | Qwen4-35B-A3B Q8_0 | check | 41.86 | 47.7 | 13.9 | 667.99 | 310 | -53.5 |
| 3 | M1 Max | Qwen4-35B-A3B Q4_K_M | check | 49.98 | 55.9 | 11.9 | 613.99 | 310 | -49.4 |
| 3 | M1 Max | Qwen4-35B-A3B Q8_0 @21k | check | 39.8 | 45.2 | 13.5 | 612.7 | 305 | -50.2 |
| 3 | M1 Max | Qwen4-35B-A3B Q8_0 @52k | check | 37.8 | 41.9 | 10.9 | 597.1 | 298 | -50.1 |
| 3 | M1 Max | Qwen4-35B-A3B Q8_0 @99k | check | 35.3 | 37.8 | 7.1 | 572.5 | 288 | -49.7 |

- Decode: fit points mean |error| 2.8% (max 8.3%); held-out points mean 10.9% (max 18.1%: M5 Pro F16 / Q8_0 under-estimated by 15-18%;
  M1 Max Qwen4 over-estimated by 7-14%, its build b12973 is older than source 2's).
- Prefill: within 6% on the sweeps above 4k; pp512 points are 20-43% slower than the model (short batches). The M1 Max prefill check is
  off by -50% because its compute reference (530 tok/s Llama-2-7B pp512) is from llama.cpp's 2023 build; the three tiers all use the
  current build, so this does not apply to them, but it shows that the prefill side is the less certain one. Prefill is 3-15% of the
  estimated minutes per task for most rows.
- Main uncertainties: beta_full rests on one dense model (Qwen3.8-27B); Muse, Inkling, Flint, LFM3 and Nanbeige use it at ~70-120k
  context, where the KV term is 15-90% of decode time. eta_moe rests on Qwen4 alone and is applied to every MoE (NemoChonk, Inkling, Flint).
