# HLE-Diamond

[cais/hle-diamond](https://huggingface.co/datasets/cais/hle-diamond): 1,000 expert questions, half knowledge and half reasoning,
272 with an image. Gated: never publish its questions or answers. A pilot, not part of the leaderboard index.

- **Images count:** image questions are never left out, so models that can see are rewarded. A text-only model gets them wrong:
  set `HLE_NO_IMAGES=1` (they are not sent). A model that can see must be served with its projector instead, never with this.
- **Launch:** `launch.sh` starts one `cpu-basic` job per model through HF Inference Providers. Local quants: `BENCHMARK=hle
  LIMIT=300` with a row's usual `scripts/launch_job.sh` settings plus `GGUF_MMPROJ`, or the queue suite `hle-pilot`.
  A server whose context is not above 131,072 tokens needs a lower `HLE_MAX_TOKENS`.
- **Subset:** `--limit 300` keeps the full set's shares of image, knowledge and reasoning questions.
- **Prompts and judge:** the official evaluator's prompts, graded by `openai/gpt-oss-120b` (medium effort), so scores can differ
  from those published elsewhere.
- **Results:** private dataset `OpenEvals/hle-diamond-results`, by question id, without the questions or gold answers.
