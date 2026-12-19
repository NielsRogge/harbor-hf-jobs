# Physical-Engineering's Last Exam (PLE): results

Results of open models on the 29 dev tasks of
[Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam),
run by Hugging Face with this repository: Harbor 0.20.0, every trial in an HF Jobs sandbox, models
served through [Inference Providers](https://huggingface.co/docs/inference-providers). Score = mean
reward over the 29 tasks (each task: mean of 3 attempts), ×100, as on the
[PLE leaderboard](https://ple-bench.com/leaderboard?set=dev).

| Model | Codex (leaderboard harness) | terminus-2 (150-turn cap) | Provider (terminus-2 / Codex) | Dates |
|---|---|---|---|---|
| [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 34.0 | 35.3 | deepinfra / together | 2026-12-07 |
| [tencent/Hy4](https://huggingface.co/tencent/Hy4) | – | 34.9 | deepinfra | 2026-11-30 |
| [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | 33.5 | 23.1 | primeintellect | 2026-11-29/30, Codex 2026-12-03 |
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 24.8 | 27.7 | akashml | 2026-12-04/05 |
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | 21.6 | 27.3 | fireworks-ai / together | 2026-11-17, Codex 2026-12-03 |
| [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) ¹ | 27.2 | 21.1 | amazon-bedrock / relace | 2026-12-07/08 |
| [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | – | 26.6 | deepinfra | 2026-11-30 |
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 23.6 | 15.7 | primeintellect / deepinfra | 2026-11-29/30, Codex 2026-12-03/04 |
| [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) | – | 17.2 | deepinfra | 2026-11-30 |

¹ Ergo ran in [Modal](https://modal.com) sandboxes instead of HF Jobs sandboxes (Harbor's Modal
environment; same tasks, verifiers, judge and harnesses; agent phase offline, checked in every trial).
Ergo takes no image input on any Inference Provider, so in its Codex run the images Codex attaches
(`view_image`) were replaced by a text note saying the model accepts text only; the drawing-heavy
data-hall tasks score 0 or near 0 with both harnesses. Its `division-26-specifications` Codex attempts
were cut short by relace's rate limit (huge requests; also at 2 concurrent) and are kept as scored.

Codex runs before 2026-12-03 went through a relay that did not pass the model's reasoning back
between turns. Those scores were lower and are superseded: Inkling-2-Small 27.8, GLM-5.3-Flash
15.2 (fireworks-ai; a together control without reasoning scored 15.3), Inkling-2-Mini 21.2
(primeintellect).

## Pi 1.10 (single attempt)

A second protocol, used for the [Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard):
the [Pi](https://pi.dev) 1.10.0 coding agent (built-in MCP client) (world tasks reached
through their MCP servers), **1 attempt** per task, **2× the task time limits** (data-hall tasks up to
12 hours), dataset revision `cff3e54`. Same sandboxes, verifiers and Claude Opus 5.5 judge as above.
Not comparable one-to-one with the 3-attempt Codex and terminus-2 scores.

| Model | Pi 1.10 | Provider | Dates |
|---|---|---|---|
| [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 33.6 | inferact-vllm | 2026-12-18/19 |

DeepSeek-V4.1-Flash-1214: 29/29 tasks graded (world tasks 30.3, others 36.0). Both data-hall MEP
routing tasks scored 0 (`data-hall-mep-routing-offset` hit the 12-hour limit). The run was stopped
at 27/29 tasks to free capacity and the last two tasks were resumed in a second run.

## Protocol

The protocol below is for the Codex and terminus-2 table.

- **Tasks:** all 29 dev tasks, 3 attempts each. Dataset revision `9ca4de8` (release 0.4.7), except
  GLM-5.3-Flash with terminus-2, which ran on `e0c21fa` before the dataset was re-published; the two
  tasks that differ between the revisions (`data-hall-mep-routing`, `data-hall-mep-routing-offset`)
  scored 0 in every run except GLM-5.3-Flash with Codex (0.14 on the second) and Kimi-K3.1-Pro with
  Codex (0.674 in one attempt on the second).
- **Grading:** the official verifiers: automated checks, plus Claude Opus 5.5 as the judge for
  rubric-graded tasks (the PLE README's documented route). The 17 tasks with task-image verifiers
  are graded in their own task image.
- **Codex:** codex 0.162.1, reasoning effort high, web search disabled, no turn cap, 6-hour agent
  limit per task, as on the PLE leaderboard. Codex runs inside the task sandbox and reaches the
  model through a local relay that serves the Responses API over Chat Completions and passes the
  model's reasoning back between turns (as `reasoning_content`).
- **terminus-2:** Harbor's terminus-2, capped at 150 turns, no image input and no MCP client (world
  tasks reached through their web apps and the MCP gateway with `curl`). Not the leaderboard
  harness.
- **Sandboxes:** HF Jobs CPU sandboxes sized to each task. No-network tasks are confined with
  Landlock; world tasks run from prebuilt images with only their own loopback services reachable.
- **Re-runs:** trials lost to infrastructure failures (sandbox API errors, provider errors) were
  re-run and replace the failed attempt; each task still has 3 graded attempts. Agent failures
  (time limit, turn cap, crashes, no submission) count as graded attempts.
- **Known limits:** in Codex runs, the image-heavy data-hall tasks hit provider limits and those
  attempts are scored as graded: together's 64-image limit (GLM-5.3-Flash: 3 attempts), the
  router's 30 MB image limit (Inkling-2-Small: 1), and deepinfra not accepting these requests at
  all (Inkling-2-Mini: all 9 data-hall attempts). Rate-limited (429) attempts were re-run.
  Qwen4-35B-A3B's Codex run hit no provider limit on these tasks; akashml rate-limited 27 of its
  Codex attempts (re-run, some several times, until each task had 3 attempts not cut short by a 429).
  Kimi-K3.1-Pro's Codex run used together because deepinfra's route refuses requests with 40+
  images; it hit no image limit. Three of its Codex attempts on `pre-application-capacity-response`
  ended in a relay stream timeout (the relay sent codex no keep-alive while a long tool call
  streamed) and were re-run, two of them after a relay fix.

Per-task tables, costs and the commands that reproduce each score from the run results are in
[`docs/HANDOFF.md`](HANDOFF.md). Traces are kept in a private dataset because they contain task
data from the gated benchmark.
