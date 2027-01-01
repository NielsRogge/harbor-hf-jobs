# AA-Omniscience

[AA-Omniscience-Public v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1): 300 knowledge
questions without tools. A model gains a point for a correct answer, loses one for a wrong answer, and loses nothing for saying
it doesn't know. Not part of the leaderboard index.

- **Launch:** `launch.sh` starts one `cpu-basic` job per model through HF Inference Providers. For a local server, pass
  `--base-url`.
- **Local quants:** `BENCHMARK=omniscience N_ATTEMPTS=3` with a row's usual `scripts/launch_job.sh` settings, or a queue suite
  (`om-qwen4`, `om-index`: the quants on the index).
- **Effort:** each model runs at its highest reasoning effort.
- **Score:** index = 100 x (correct - incorrect) / questions, from -100 to 100; also accuracy, and hallucination rate =
  incorrect / (all answers that are not correct).
- **Judge:** `openai/gpt-oss-120b` (medium effort) with the dataset card's grader prompt. Artificial Analysis uses GPT-5.6 Luna,
  so our scores are not directly comparable with theirs.
- **Results:** private dataset `OpenEvals/aa-omniscience-results`, by question id, without the questions or gold answers.
