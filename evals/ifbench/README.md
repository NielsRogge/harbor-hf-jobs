# IFBench via Inference Providers

`ifbench_eval.py` evaluates a model served by
[Inference Providers](https://huggingface.co/docs/inference-providers) on
[IFBench](https://huggingface.co/datasets/allenai/IFBench_test): 300 single-turn prompts, each with
one or two output constraints checked by a verification function.

None of the Harbor or sandbox machinery is needed here. The script makes one chat completion per
prompt through `router.huggingface.co` and scores the answers locally with Ai2's verifiers.

## Run

```bash
export HF_TOKEN=hf_...
uv run evals/ifbench/ifbench_eval.py --limit 5            # smoke test
uv run evals/ifbench/ifbench_eval.py                       # all 300 prompts
uv run evals/ifbench/ifbench_eval.py --push-to-hub <you>/ifbench-results
```

Defaults: `thinkingmachines/Inkling-2-Mini` on provider `primeintellect`, temperature 1.0 (the
model's `generation_config.json`), `max_tokens` 32768, the model's default reasoning effort, 16
concurrent requests. The IFBench paper uses temperature 0, but with greedy decoding Inkling-2-Mini
falls into reasoning loops (see Results), so match the sampling settings to the model you evaluate.
Use `--model`, `--provider` (or `auto`) and `--reasoning-effort` to change them. Usage is billed to
`--bill-to` (defaults to `$HF_BILL_TO`, sent as `X-HF-Bill-To`).

Outputs go to `results/<model>__<provider>__t<temperature>/`:

| File | What |
|---|---|
| `responses.jsonl` | Raw generations: answer, reasoning, `finish_reason`, usage. Doubles as a cache, so a rerun resumes and retries only failed prompts |
| `scores.jsonl` | Per-prompt, per-constraint strict and loose verdicts |
| `summary.json` | Prompt- and instruction-level accuracy, strict and loose, plus missing/truncated/empty counts |

`--score-only` re-scores an existing `responses.jsonl` without calling the model.

## Traces for the Hub viewer

`to_traces.py` turns a results folder into one
[Session Trace Simple Format](https://huggingface.co/docs/hub/en/session-traces-format) file per
prompt, which the Hub's [trace viewer](https://huggingface.co/docs/hub/en/agent-traces) renders: the
prompt, the reasoning as a thinking block, and the answer, with the constraint verdicts, finish
reason and usage in the session header.

```bash
python evals/ifbench/to_traces.py results/<model>__<provider>__t1.0 traces/t1
hf upload <you>/<dataset> traces . --repo-type dataset
```

Example: [OpenEvals/inkling-2-mini-ifbench-traces](https://huggingface.co/datasets/OpenEvals/inkling-2-mini-ifbench-traces).
Data Studio does not process private datasets of non-PRO accounts, so check the viewer on a public
dataset or a PRO/Enterprise namespace.

## Scoring

- **Metric.** The headline number is **prompt-level loose accuracy** (see the dataset's
  `eval.yaml`): a prompt counts only if all its constraints pass, where "loose" also accepts the
  answer with `*` removed and/or its first or last line dropped.
- **Verifiers.** These come from the `ifbench` package, installed from
  [allenai/IFBench](https://github.com/allenai/IFBench) pinned to commit `4889186`. It isn't on
  PyPI, despite what that README says. The strict and loose logic copies Ai2's `evaluation_lib.py`.
  On Ai2's `data/sample_output.jsonl`, this script and Ai2's `run_eval.py` give identical
  per-constraint verdicts on all 300 prompts.
- **kwargs.** In the HF copy of the dataset, every `kwargs` dict carries every possible key, with
  `None` for unused ones. Ai2's checkers reject those, so they are dropped before scoring.
- **Reasoning.** It's removed before scoring. Providers that return it in a separate field
  (`reasoning` / `reasoning_content`) need nothing extra, and inline `<think>…</think>` blocks are
  stripped. An answer cut off by `max_tokens` is scored as is and counted in
  `truncated_responses`.
- **NLTK data.** The verifiers download NLTK data on first use. Behind a proxy that NLTK
  refuses, fetch `tokenizers/punkt`, `tokenizers/punkt_tab`, `corpora/stopwords` and
  `taggers/averaged_perceptron_tagger_eng` from `nltk_data` yourself and set `NLTK_DATA`.

## Results

`thinkingmachines/Inkling-2-Mini` on Prime Intellect, 2026-11-30, `max_tokens` 32768, default
reasoning effort, one run of all 300 prompts per setting. Answers and per-constraint verdicts are in
[OpenEvals/inkling-2-mini-ifbench](https://huggingface.co/datasets/OpenEvals/inkling-2-mini-ifbench), and the same
generations as Session Traces are in
[OpenEvals/inkling-2-mini-ifbench-traces](https://huggingface.co/datasets/OpenEvals/inkling-2-mini-ifbench-traces).

| Temperature | Prompt loose | Prompt strict | Instr. loose | Instr. strict | No answer (hit `max_tokens`) | Cost |
|---|---|---|---|---|---|---|
| **1.0** (model default) | **73.3** | 69.3 | 75.6 | 71.2 | 7 | $0.52 |
| 0 (IFBench paper) | 49.3 | 47.0 | 49.4 | 47.4 | 111 | $1.26 |

- At temperature 0, the 111 unanswered prompts are degenerate repetition loops in the reasoning
  (e.g. `"kayak" no` repeated until the limit). On the 189 it answered, it scored 78.3% prompt-level
  loose. The model card lists repetitive reasoning loops as a known limitation.
- At temperature 1.0, the 7 unanswered prompts are long but not repetitive reasoning. On the 293
  answered, it scored 75.1%. The headline is a single sampled run, so expect roughly ±2.6 points of
  sampling noise (one standard error).
