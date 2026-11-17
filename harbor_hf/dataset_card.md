---
pretty_name: PLE Harbor agent traces (private)
tags:
- agent-traces
- harbor
- ple
configs:
- config_name: default
  data_files:
  - split: train
    path: traces/**/*.jsonl
---

# PLE Harbor agent traces (private)

Agent traces from running [Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam)
dev tasks with [Harbor](https://github.com/laude-institute/harbor) (terminus-2 agent), sandboxed on
Hugging Face Jobs with [harbor-hf-jobs](https://github.com/NielsRogge/harbor-hf-jobs).

**Keep this dataset private.** The traces contain PLE task prompts and project file contents, and
PLE's access terms forbid redistributing the benchmark data.

| Path | Contents |
|---|---|
| `traces/<job>/<trial>.jsonl` | One session per trial in the [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format); the header line carries task, model, reward and token counts |
| `runs/<job>.tar.gz` | The full Harbor job directory (results, grader logs, submissions) |
