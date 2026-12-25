# API evals: AutomationBench and AA-Omniscience

Non-agentic-coding benchmarks for models served by HF Inference Providers. They run as `cpu-basic` jobs, so they use
no GPU and need no slot in the GPU queue. The jobs carry the label `api-eval=1` and show up in the eval jobs monitor.

| Benchmark | What runs | Score | Results (private) |
|---|---|---|---|
| AutomationBench v1.0.6 | fixed subset of 300 of the 600 public tasks, 1 attempt | share of tasks fully completed | `OpenEvals/automationbench-results` |
| AA-Omniscience-Public v1.1 | all 300 questions, 3 attempts | index = 100 × (correct − incorrect) / questions | `OpenEvals/aa-omniscience-results` |

```bash
LIMIT=1 bash evals/api/launch.sh   # smoke test: 1 question, or 1 task per domain
bash evals/api/launch.sh           # the real runs
```

- **Subset:** the 50 tasks of each of the 6 domains whose names have the lowest SHA-256, at a pinned commit. `summary.json`
  records a digest of the list; compare only runs with the same digest.
- **Judge:** Omniscience answers are graded by `openai/gpt-oss-120b` (medium effort) with the dataset card's grader prompt.
  Artificial Analysis uses GPT-5.6 Luna, so our index is not directly comparable with theirs. AutomationBench needs no judge.
- **Settings:** one pinned provider per model, the model's default reasoning effort, and the provider's default sampling.
- **Check before publishing a score:** `missing` and `truncated` (Omniscience), `tasks` = `tasks_expected` and
  `ended_without_stop` (AutomationBench: tasks ended by an API error, the output limit or the 50-step cap).
- A job that stops early continues when launched again: Omniscience per question, AutomationBench per domain.
