---
pretty_name: DeepSWE Harbor agent traces (private)
tags:
- agent-traces
- harbor
- deep-swe
configs:
- config_name: default
  data_files:
  - split: train
    path: traces/**/*.jsonl
---

# DeepSWE Harbor agent traces (private)

Agent traces from running [DeepSWE](https://huggingface.co/datasets/datacurve/deep-swe) (113
long-horizon software-engineering tasks) with [Harbor](https://github.com/laude-institute/harbor)
and terminus-2, sandboxed on Hugging Face Jobs with
[harbor-hf-jobs](https://github.com/NielsRogge/harbor-hf-jobs) (`BENCHMARK=deep-swe`). Models are
served through Inference Providers or, for GGUF quants, by llama-server inside the run job
(`GGUF_REPO`/`GGUF_QUANT`); the job name carries the model and quant.

Keep this dataset private: DeepSWE is gated, held-out evaluation data, and the traces contain
task instructions, repository files and the hidden tests' output.

| Path | Contents |
|---|---|
| `traces/<job>/<trial>.jsonl` | One session per trial in the [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format); the header line carries task, model, reward and token counts |
| `runs/<job>.tar.gz` | The full Harbor job directory (results, verifier logs, model.patch per trial) |
| `results/<job>.json` | Per-task rewards of each run, updated while it runs |
