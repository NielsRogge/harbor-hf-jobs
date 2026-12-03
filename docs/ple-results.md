# Physical-Engineering's Last Exam (PLE): results

Results of open models on the 29 dev tasks of
[Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam),
run by Hugging Face with this repository: Harbor 0.20.0, every trial in an HF Jobs sandbox, models
served through [Inference Providers](https://huggingface.co/docs/inference-providers). Score = mean
reward over the 29 tasks (each task: mean of 3 attempts), ×100, as on the
[PLE leaderboard](https://ple-bench.com/leaderboard?set=dev).

| Model | Codex (leaderboard harness) | terminus-2 (150-turn cap) | Provider | Dates |
|---|---|---|---|---|
| [tencent/Hy4](https://huggingface.co/tencent/Hy4) | – | 34.9 | deepinfra | 2026-11-30 |
| [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | 27.8 | 23.1 | primeintellect | 2026-11-29/30 |
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 15.2 | 27.3 | fireworks-ai | 2026-11-17/19 |
| [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | – | 26.6 | deepinfra | 2026-11-30 |
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 21.2 | 15.7 | primeintellect | 2026-11-29/30 |
| [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) | – | 17.2 | deepinfra | 2026-11-30 |

## Protocol

- **Tasks:** all 29 dev tasks, 3 attempts each. Dataset revision `9ca4de8` (release 0.4.7), except
  GLM-5.3-Flash, which ran on `e0c21fa` before the dataset was re-published; the two tasks that
  differ between the revisions (`data-hall-mep-routing`, `data-hall-mep-routing-offset`) scored 0 for
  every model and harness.
- **Grading:** the official verifiers: automated checks, plus Claude Opus 5.5 as the judge for
  rubric-graded tasks (the PLE README's documented route). The 17 tasks with task-image verifiers
  are graded in their own task image.
- **Codex:** codex 0.162.1, reasoning effort high, web search disabled, no turn cap, 6-hour agent
  limit per task, as on the PLE leaderboard. Codex runs inside the task sandbox and reaches the
  model through a local relay.
- **terminus-2:** Harbor's terminus-2, capped at 150 turns, no image input and no MCP client (world
  tasks reached through their web apps and the MCP gateway with `curl`). Not the leaderboard
  harness.
- **Sandboxes:** HF Jobs CPU sandboxes sized to each task. No-network tasks are confined with
  Landlock; world tasks run from prebuilt images with only their own loopback services reachable.
- **Re-runs:** trials lost to infrastructure failures (sandbox API errors, provider errors) were
  re-run and replace the failed attempt; each task still has 3 graded attempts. Agent failures
  (time limit, turn cap, crashes, no submission) count as graded attempts.
- **Known limit:** in codex runs, trials whose image history exceeded the router's 30 MB
  per-request limit ended early and are scored as graded (Inkling-2-Mini: 1 trial,
  Inkling-2-Small: 4, all on data-hall tasks).

Per-task tables, costs and the commands that reproduce each score from the run results are in
[`docs/HANDOFF.md`](HANDOFF.md). Traces are kept in a private dataset because they contain task
data from the gated benchmark.
