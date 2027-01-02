# Building the leaderboard

How the data files of the [Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) are
built. What is shown, hidden and ranked is in [LEADERBOARD_RULES.md](LEADERBOARD_RULES.md).

## Adding a model

Its rows go in `harbor_hf/models.yaml` (one per quant: repo, serving settings, GPU, leaderboard names); the file's header
explains the fields. Then name their keys in a suite in `scripts/queue_suites.py`, which decides what runs on which
benchmark. Never rename a key: job names and queue labels are built from it, and that is how the queue knows what has
already run.

## Builders

The builders write local files and publish nothing. Run them from the repository root with the project dependencies
installed and an `HF_TOKEN` that can read OpenEvals' private datasets.

| Script | Output |
|---|---|
| `scripts/build_index_json.py` | `index.json` and optional private per-task outcomes |
| `scripts/build_tb_json.py` | `tb21.json` or `tb41.json` |
| `scripts/build_ab_json.py` | `automationbench.json` |
| `scripts/build_omniscience_json.py` | `omniscience.json` |
| `scripts/build_speed_json.py` | `speed.json` |
| `scripts/grade_results_json.py` | An updated copy of the DeepSWE board's `results.json` |
| `scripts/build_ple_json.py` | `ple.json` from the Hub or a local directory of run summaries |

Shared code lives in `scripts/build_leaderboard/`. The reader in `io.py` pins each traces dataset to one commit,
lists only `results/` and downloads the selected summaries. It also provides the UTF-8 JSON writer.
Use `models.py` for names and links derived from `harbor_hf/models.yaml`, and `runs.py` for the queue rows
and run order shared by DeepSWE, Terminal-Bench and the index. PLE selects timestamped runs in its own builder.

## Index

The live index is **v0.3**: (DeepSWE + Terminal-Bench 2.1 + AutomationBench) / 3, all with Pi. The script still defaults
to v0.2, so pass the version:

```bash
EFFORT_LABELS=1 python scripts/build_index_json.py index.json --version v0.3
```

The script's docstring has the scoring rules and the other options (first attempts only, an earlier date, comparing with
the live file). The full steps for a rebuild and publish are in [INDEX_V03_SWITCH.md](INDEX_V03_SWITCH.md), steps 2-6.

## Memory figures before every publish

Every ranked local row must have the memory figures the memory charts read, or it is left off them. Compute them before
publishing: GGUF/EXL3 rows `min_vram_gb` / `min_unified_gb` (`scripts/gguf_memory.py`; add a `--kv` preset for a new
architecture) and, for llama.cpp, `experts_gb` (0 for a dense model); vLLM rows `vllm_mem` (`scripts/vllm_memory.py`:
the checkpoint in `CHECKPOINTS`, its base model in `KV`). A new base model also needs a `KV_SPLIT` entry in the Space's
`index.html`. Then check the files about to be uploaded; it exits 1 and names the rows if any figure is missing
(its docstring lists what each engine's rows need):

```bash
python scripts/space_memory_check.py DIR        # DIR: the new results.json, index.json and index.html
python scripts/space_memory_check.py --space    # the live Space
```

## Ties between leaderboard rows

Which gaps in the index are real? `harbor_hf/ties.py` compares each row with the next one, overall and within
its base model, on the same tasks and averaged over repeat attempts. It needs `index.json` and the private
per-task rewards behind it:

```bash
EFFORT_LABELS=1 python scripts/build_index_json.py index.json --version v0.3 --outcomes outcomes.json
python -m harbor_hf.ties index.json outcomes.json ties.json
python scripts/space_ties.py publish ties.json   # live leaderboard: adds the "Which gaps are real?" section
```

`python -m harbor_hf.bootstrap` compares any two rows by their run names; `/` separates repeat attempts.
