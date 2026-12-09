# Agent instructions for harbor-hf-jobs

## Where things are published: the OpenEvals org

Everything this project publishes to the Hub goes to the **`OpenEvals`** org, never to
`huggingface` or a personal namespace. That covers:

- traces and run archives (`TRACES_REPO`, the profiles' `traces.repo`):
  `OpenEvals/<benchmark>-harbor-traces`, e.g. `OpenEvals/deep-swe-harbor-traces`,
  `OpenEvals/ple-harbor-traces`, `OpenEvals/terminal-bench-harbor-traces`,
  `OpenEvals/lhtb-harbor-traces`;
- audits, score tables, result files and any other dataset;
- figures and other files in buckets (e.g. `OpenEvals/hub-agent-evals-blog-figures`);
- new models, Spaces or collections made for this work.

Before any upload, check that the target repo starts with `OpenEvals/`. Some shells have
`TRACES_REPO` exported to an old value, so pass `TRACES_REPO=OpenEvals/...` explicitly when
launching a run. If a profile, script or doc still names a `huggingface/...` repo as a target,
change it to `OpenEvals/...`.

Traces and run archives contain benchmark task files (gated or held-out data such as DeepSWE,
PLE and LHTB's hidden graders): those datasets stay **private**. `harbor_hf/upload.py` and
`harbor_hf/live.py` create them private and refuse a public one; never make them public.

Older runs live in `huggingface/lhtb-harbor-traces`, `huggingface/terminal-bench-harbor-traces`
and `huggingface/deep-swe-harbor-traces` (the first DeepSWE smoke test, since copied to
`OpenEvals/deep-swe-harbor-traces`). Docs that cite them
refer to that history. Read from them as needed, but write new runs only to OpenEvals.

## Compute and billing

HF Jobs (orchestrator and sandboxes) and Inference Providers run and bill under the
`huggingface` namespace: `HF_BILL_TO=huggingface`, `HF_JOBS_NAMESPACE=huggingface`. Running a
job is not publishing; its outputs still go to OpenEvals.

## Running

See `README.md` (layout, launching runs, profiles) and `docs/HANDOFF.md` (state of past runs).
Runs execute committed code (`scripts/launch_job.sh` ships `GIT_REF`), so commit before
launching. Self-hosted GGUF quants: `GGUF_REPO` + `GGUF_QUANT` (README, "DeepSWE and GGUF
quants").
