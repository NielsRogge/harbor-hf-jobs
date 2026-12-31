# PerceptionBench

[moonshotai/PerceptionBench](https://huggingface.co/datasets/moonshotai/PerceptionBench): 3,000 short-answer questions on
ten visual perception skills. `run.py` follows Moonshot's `eval/eval.py` (messages, 65,536-token limit, judge prompt; like
theirs, it does not send the dataset's `hint` column). `openai/gpt-oss-120b` is the judge, as in the paper.

- **Launch:** `launch.sh` starts one `cpu-basic` job per model through HF Inference Providers. For a local server, pass
  `--base-url`.
- **Local GGUF quants:** `BENCHMARK=perceptionbench LIMIT=1000 GGUF_MMPROJ=mmproj-F16.gguf` with a row's usual
  `scripts/launch_job.sh` settings, or a queue suite (`pb-qwen4`). llama.cpp needs the projector to see images, and
  `LLAMA_ARGS="--image-min-tokens 64 --image-max-tokens 16384"` (Qwen4's own limits), or it shrinks large ones to about
  2,000 tokens and leaves tiny ones smaller than on the API.
- **Effort:** each model runs at its highest reasoning effort, as in the paper.
- **Subset:** questions run in one fixed order. Every prefix keeps the balance over the ten skills and the mix of derived
  (60%) and newly written (40%) questions, so `--limit 1000` is part of the full run.
- **Score:** accuracy. A cut-off answer without text counts as wrong, as in Moonshot's evaluator. An API error does not: it
  is listed under `missing`, and a second launch fills it in.
- **Results:** private dataset `OpenEvals/perceptionbench-results`, by question index, without the questions or answers.
  The benchmark is CC BY-NC 4.0.
