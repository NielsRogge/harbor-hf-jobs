---
pretty_name: LHTB Harbor agent traces (private)
tags:
- agent-traces
- harbor
- lhtb
configs:
- config_name: default
  data_files:
  - split: train
    path: traces/**/*.jsonl
---

# LHTB Harbor agent traces (private)

Agent traces from running [Long-Horizon Terminal-Bench 2.0](https://huggingface.co/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench)
(77 tasks) with [Harbor](https://github.com/laude-institute/harbor) 0.20.0 + LHTB's
continue-until-timeout harness (terminus-2 agent), sandboxed on Hugging Face Jobs with
[harbor-hf-jobs](https://github.com/NielsRogge/harbor-hf-jobs) (`MODE=lhtb`, see `docs/LHTB.md`).

**Keep this dataset private.** The run archives contain the task folders, including the hidden
graders (`tests/`), which LHTB withholds from its public dataset; the traces contain task prompts
and terminal output.

| Path | Contents |
|---|---|
| `traces/<job>/<trial>.jsonl` | One session per trial in the [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format); the header line carries task, model, reward and token counts. Continue-until-timeout phases are concatenated in order |
| `results/<job>.json` | Live per-task summary of a run (rewards, errors), updated while it runs |
| `runs/<job>.tar.gz` | The full Harbor job directory (results, checkpoint verifier logs, phase audits, trajectories) |

Score a run with `python -m harbor_hf.lhtb_score <extracted job dir> [<re-run dir> ...]`
(solved = reward >= 0.95 out of 77, as on the LHTB 2.0 leaderboard).
