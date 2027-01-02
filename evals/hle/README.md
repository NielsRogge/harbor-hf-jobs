# HLE-Diamond

[cais/hle-diamond](https://huggingface.co/datasets/cais/hle-diamond): 1,000 expert questions, half knowledge and half reasoning,
272 with an image. Gated: never publish its questions or answers. A pilot, not part of the leaderboard index.

- **Images count:** image questions are never left out, so models that can see are rewarded. A text-only model gets them wrong:
  set `HLE_NO_IMAGES=1` (they are not sent). A model that can see must be served with its projector instead, never with this.
  One exception: AtomicChat's Hy4.1-flash Uncensored AD-Q5_K-Q4_K_M (`hy41acu-adq5q4`) runs text only (2027-01-02), since its
  projector run failed (`queue_suites.HLE_HY_TEXT`); its results are in `<run>__txt` (`<run>__a<n>__txt`), and summary.json
  says `no_images: true` with `image_questions` and `not_sent`: show that setting wherever its HLE score appears.
- **Launch:** `launch.sh` starts one `cpu-basic` job per model through HF Inference Providers. Local quants: `BENCHMARK=hle
  LIMIT=300` with a row's usual `scripts/launch_job.sh` settings plus `GGUF_MMPROJ`, or the queue suite `hle-pilot`.
  A server whose context is not above 131,072 tokens needs a lower `HLE_MAX_TOKENS`.
- **Subset:** `--limit 300` keeps the full set's shares of image, knowledge and reasoning questions.
- **Prompts and judge:** the official evaluator's prompts, graded by `openai/gpt-oss-120b` (medium effort), so scores can differ
  from those published elsewhere.
- **Results:** private dataset `OpenEvals/hle-diamond-results`, by question id, without the questions or gold answers.

## Paid API runs: hard spend cap

`run.py --max-usd X` (launch.sh `MAX_USD=X`) caps what one results folder may cost, model and judge calls together, at the
router's list prices. Before sending a call it reserves the worst case (the prompt, estimated high, plus `max_tokens` of
output), and it does not send a call that could pass the cap. Each call is then charged its reported usage. A call that
failed without usage is charged its whole reservation (or only its prompt, if the server refused it with an HTTP status).
The spend of earlier jobs on the folder (summary.json `spend_usd`) counts toward the cap. summary.json records `max_usd`,
`spend_usd` and the prices used. Questions a cap leaves unsent are missing (the job exits 1), and a relaunch with a higher
cap fills them in.
