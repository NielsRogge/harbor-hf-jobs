# Frontier API rows: Claude Opus 5.6 and GPT-6.3-Astra

User, 2027-01-02 ~14:35 UTC: benchmark Opus 5.6 (Anthropic) and GPT-6.3-Astra (OpenAI) as CPU jobs, added to the index
and hidden by default. Rows `api-opus56` and `api-gpt63astra` (`harbor_hf/models.yaml`); code in `harbor_hf/frontier.py`,
`harbor_hf/relay.py`, `harbor_hf/pi_config.py` (`frontier_config`); board rules in `docs/LEADERBOARD_RULES.md` section 1.

## How a call travels

Pi (pi@1.10.0) speaks each provider's API natively: `anthropic-messages` for Opus, `openai-responses` for GPT. It talks to
`relay.py` on the orchestrator (`HF_RELAY_API`), one relay per trial, and the sandbox reaches it through the relay link.
The provider's key never enters a sandbox; Pi gets a dummy key. The relay:

- sends the call to a host fixed in code, `api.anthropic.com` or `api.openai.com`. It never reads a base URL from the
  environment.
- uses the provider's own auth: for Anthropic `x-api-key` and `anthropic-version: 2023-06-01` (no Bearer); for OpenAI,
  Bearer. It never sends X-HF-Bill-To.
- forwards only `POST /v1/messages` or `POST /v1/responses`, unconverted, and answers 403 to anything else.
- pins the model and the effort. Opus: `thinking: {type: "adaptive"}`; `disabled` and `budget_tokens` become adaptive, and
  `output_config.effort` is set to `max`. GPT: `reasoning.effort` is set to `max`, with `store: false` and `include`
  `["reasoning.encrypted_content"]`.
- prices every call from its usage and enforces the job's spend cap (below).

The key comes from `EVAL_ANTHROPIC_API_KEY` or `EVAL_OPENAI_API_KEY`. `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` are only a
fallback: in a shell that runs Claude Code, `ANTHROPIC_API_KEY` can be Claude Code's own key.
`scripts/launch_job.sh` passes the key as a per-job secret, as it does `JUDGE_API_KEY`. A queue build never carries it.

## Opus 5.6 preserved thinking and Pi's compaction

**Problem.** Opus 5.6 binds each thinking block to the conversation that came before it. When a request's earlier history
differs from the history the block was made with, the request fails with a 400 by default, on every account.

Pi's auto-compaction keeps the most recent turns:

- It runs when the context goes over `contextWindow - reserveTokens`.
- It summarizes the older messages into one user message (`compactionSummary`).
- It then resends the turns from `firstKeptEntryId` unchanged. Their signed thinking blocks are included, because
  `transformMessages` keeps same-model thinking blocks.

Those retained blocks were made after the full history, so after the summary their history no longer matches. The first
request after a compaction would fail with a 400 and end the trial.

**Fix: the API's supported opt-in.** The relay adds these to every Opus request:

- `thinking.block_binding.prefix_mismatch_behavior: "drop_block"`;
- the beta header `anthropic-beta: thinking-binding-controls-2026-08-01`, merged with any betas Pi sends. The field is a 400
  without the header.

The API then drops exactly the retained turns' blocks. It lists them in `input_transformations` (`thinking_dropped`), and the
relay counts them in `relay-stats.json` under `thinking_dropped`. Every block made after the compaction is kept.

Append-only turns lose nothing, because nothing else in Pi edits history. Errored or aborted assistant turns are skipped
whole, and whitespace-only text blocks are dropped. Both happen identically on every request, so the history stays
consistent from one request to the next.

**Rejected alternatives.**

- Stripping the retained turns' thinking in the relay would need the relay to detect compactions.
- Pi's own `compat.supportsMidConvoEffort` also sends drop_block, but it fixes the top-level effort at "low" and sets the
  effort per message. We want a plain `max`.

GPT-6.x drops reasoning silently after an edit (prefix mismatch), so it needs no fix. Test:
`tests/test_frontier_api.py::test_anthropic_compaction_shape`, on a recorded Pi request shape after a keep-tail compaction.

Opus compaction summaries at effort max need a large output budget. Pi sends the summary request with the model's own
`maxTokens` (128,000 here) and `cacheRetention: "none"`.

## Prompt caching

- **Anthropic.** Pi puts `cache_control: {type: "ephemeral"}` on the system prompt, the last tool and the last user or
  tool-result block: 3 breakpoints, 5-minute TTL. `PI_CACHE_RETENTION=long` gives a 1-hour TTL (cache writes at 2x
  input), which `launch_job.sh` passes through. Pi's thread feature stays off: the relay's URL is not `api.anthropic.com`,
  and `compat.supportsMessageThreads` is false.
- **OpenAI.** Caching is automatic. Pi sends `prompt_cache_key` set to the session id.
- **Usage read for the price.**
  - Anthropic: `input_tokens`, `cache_read_input_tokens` and `cache_creation_input_tokens` (with the 1-hour share from
    `cache_creation.ephemeral_1h_input_tokens`), and `output_tokens`.
  - OpenAI: `input_tokens`, which includes `input_tokens_details.cached_tokens` and `cache_write_tokens`, and
    `output_tokens`.

## Spend cap

The cap is `MAX_USD` per job, required. `scripts/frontier_api.py --max-usd` splits a total over the row's jobs. Every relay of
a job shares one ledger file (`frontier-spend.json`, under a lock) and works like this:

1. **Reserve.** Before a call goes out, the relay reserves its worst case: every input token (request bytes / 3) at the
   dearest input or cache-write rate, plus the output cap at the dearest output rate.
2. **Refuse past the cap.** If spent + in flight + this call would exceed the cap, the relay answers **402** with
   `x-should-retry: false` and an error carrying `HF_RELAY_SPEND_CAP ... out of budget`. Pi does not retry it.
   - Harbor: `pi_agent.py` raises `SpendCapReached`, so the trial counts as an infrastructure error (ungraded), not a
     model failure.
   - AutomationBench: `ab_pi.py` raises, so the task is left out and its domain counts as incomplete.
3. **Settle.** After the answer, the reservation is replaced by the call's priced cost. A stream cut mid-answer is charged
   its worst case.
4. **Log.** The running total is printed every 5 minutes (`RELAY_SPEND ...`) and at the end. Each call is appended to
   `frontier-spend.json.log`.

Prices per million tokens (`relay.PRICES`):

| Model | Input | Cache read | Cache write | Output |
|---|---|---|---|---|
| Opus 5.6 | $4 | $0.20 | $5 (5 min) / $8 (1 h) | $20 |
| GPT-6.3-Astra | $8 | $0.40 | $10 | $40 |
| GPT-6.3-Astra, input over 272k | $16 | $0.80 | $20 | $60 |

The long-context cached and cache-write prices for GPT-6.3-Astra were not given, so they are doubled, as a conservative
assumption. The rows use a 262,144-token context, so no GPT request reaches that tier.

## Running

- The suites are in `scripts/queue_suites.py` `FRONTIER_API_SUITES`: `fapi-smoke-tb21-pi` (2 TB 2.1 tasks), `fapi-tb21-pi`,
  `fapi-deepswe-pi` (113 tasks in 4 jobs) and `ab-pi-fapi` (AutomationBench attempt 1).
- They are off: the rows are in `OFF_QUEUE`, so no controller submits them.
- Launch them by hand, one row at a time, and only with the user's approval of the suite, row and cap:

      python scripts/frontier_api.py plan fapi-smoke-tb21-pi            # dry run, nothing read or launched
      FRONTIER_LAUNCH_APPROVED=1 EVAL_ANTHROPIC_API_KEY=... \
        python scripts/frontier_api.py launch fapi-smoke-tb21-pi --row api-opus56 --max-usd 20

- Before the first call, each job checks the key and the model for free (`GET /v1/models/<id>`).
- Results go to the suites' OpenEvals traces repos, private. On the boards the rows land in `hidden_rows`.
