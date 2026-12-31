# Evaluation protocol

## Retrieval-only evaluation

Run `quant-agents evaluate-retrieval --k 3 --output workspace/retrieval.json`
without an API key. Twelve visible cases label relevant document IDs or an empty
set for abstention. Hit rate, mean recall and reciprocal rank use answerable cases
only; abstention accuracy uses unanswerable cases only. An absent group produces
`null`, not a perfect score. The result retains each ranked list and fingerprints
the cases and corpus. This small development set is not a general RAG benchmark.

Compare two search settings on the same labeled queries from the repository root.

```sh
quant-agents search "turnover costs" --limit 2
quant-agents compare-retrieval --left-k 1 --right-k 3
quant-agents plan-evaluation --case-id default-comparison --trials 2
```

Precision divides relevant hits by the number of requested slots. Binary nDCG discounts relevant documents that rank farther down the list. The comparison includes both ranked lists for each query and records where nDCG or abstention changed. Supply the same local JSON corpus and labels with `--corpus` and `--cases` to evaluate another collection.

The evaluation preview above schedules four attempts across two architectures and two trials. It prints their order and combined call allowance without contacting Gemini. Use the same case, trial, architecture and seed options on `evaluate --live` to execute that schedule.

## Current evidence

The automated tests exercise mathematical invariants, SQL persistence, API failure
handling, and real ADK graph execution with scripted model responses. These prove
integration behavior on fixtures, not Gemini reasoning or multi-agent superiority.
The first live scores are in [results](results/2026-12-31-gpt-oss-20b.md).

`evals/cases.json` contains eight visible development cases. The harness runs both
architectures and writes every outcome, failed run, elapsed time, observed token
usage, and automatic checks to a JSON artifact. A model invocation is live only
when `mode` is `live`; scripted runs must never be included in quality comparisons.
Use `--trials 3 --seed 42` to repeat each case three times in a reproducibly shuffled
order. Every attempt uses its own SQLite database regardless of `DATABASE_URL`.
The artifact includes a snapshot and fingerprint of the cases, package versions,
trial numbers, execution order, and reviewer correction counts. Results are saved
after each attempt, so interrupted evaluations retain completed outcomes.

## Is single versus multi a fair comparison?

Until this revision it was not. Two implementation differences could have been
mistaken for an effect of using several agents:

| Difference | Before | Now |
|---|---|---|
| Argument guard | `run_backtest` was checked against a plan only in the multi-agent graph, because only the coordinator produced one | Both must commit to a `Plan` before any other tool runs, and the same code checks `run_backtest` against it |
| Refusal | The single agent refused in one model call; the multi-agent graph still called all four agents | `plan_gate` routes a refusal to a terminal node after the coordinator |

Model calls per run, counted in the offline tests. **These are scripted model turns.
They show the shape of each graph, not live latency, cost or quality.** A live model
can batch tool calls, retry, or fail to refuse.

| Scripted path | Single | Multi |
|---|---|---|
| Completed experiment, before | 4 | 7 |
| Completed experiment, now | 5 | 7 |
| Refused by the first agent, before | 1 | 4 |
| Refused by the first agent, now | 1 | 1 |

The single agent commits through a `record_plan` tool, which costs it one extra call.
That overhead belongs to the guard, not to the architecture. To measure what the guard
is worth, repeat the same evaluation with `--no-plan-guard`:

```sh
quant-agents evaluate --live --trials 3 --seed 42
quant-agents evaluate --live --trials 3 --seed 42 --no-plan-guard
```

The setting applies to both architectures and is saved as `plan_guard` in
`runtime_settings`. With the guard off, both prompts still ask for a plan, but a missing
plan or different backtest arguments no longer block execution. `plan_mismatches` counts
backtest calls that differ from the recorded plan in either setting. The summary reports
`plan_mismatch_rate` and `median_model_calls` beside pass rates. A run that never
recorded a plan has nothing to compare, so inspect its trace before reading zero
mismatches as agreement.

Differences that remain, and belong in any interpretation:

- **Who writes the plan.** The coordinator plans in a separate model call and the analyst
  receives that plan. The single agent is checked against its own earlier commitment. The
  guard catches later drift in both; it catches a wrong initial plan in neither. The
  `requested_configuration` score covers that case.
- **Who reviews.** The multi-agent reviewer gets canonical records in a fresh prompt. The
  single agent reviews with its own full history in context.
- **How a refusal is expressed.** The coordinator returns a `Plan` with `decision: refuse`.
  The single agent returns a refused `Review`. A refusal that wrongly contains numerical
  claims can use the correction step; an invalid plan fails the run.
- **No second opinion on refusals.** Stopping early means a wrong coordinator refusal is
  final. Nothing was lost here: the later agents were already told not to act on a
  refused plan, and the tool blocked execution.
- **How the review is submitted.** Gemini takes an output schema and tools in one request.
  Local models through LiteLLM do not, so ADK gives the single agent, which has tools, a
  `set_model_response` tool for its review. The multi-agent planner and reviewer have no
  tools and get schema-constrained output. On local models this can favor multi-agent, so
  read `invalid_output` failures before crediting the architecture.
- **What each agent is told.** Until the second local check, only the single agent saw the
  allowed parameter ranges and its output schema, through its tool definitions. The
  coordinator saw neither and refused a supported 20 bps request. Both designs now get
  ranges generated from the validator, and agents without tools see their schema. This
  was changed after a development case, before any held-out task had run, but it does
  state the rules that `h05`, `h08` and `h10` test.
- **What each agent is asked.** Until the third local check, the analyst and reviewer
  received only the previous agent's notes as their user message, never the original
  request. In that check the analyst treated the notes as pasted text and ran nothing. The
  single agent always sees the request. A handoff node now passes it on with labelled notes.
- **Shared call limit.** Both get 16 calls by default, which leaves the multi-agent graph
  less room for retries.

## Run on a local model

No key or API charge is needed. Install [Ollama](https://ollama.com/download) 0.34.4 or
newer, which changed how thinking models handle structured output, then:

```sh
pip install -e ".[local]"
ollama pull gpt-oss:20b
export QUANT_MODEL=ollama_chat/gpt-oss:20b
quant-agents evaluate --live --case-id higher-cost --case-id real-data-required --timeout-seconds 1200
```

These two development cases check the setup. If they behave, run the held-out set:

```sh
quant-agents evaluate --live --cases evals/heldout_cases.json --trials 3 --timeout-seconds 1200
```

If the run stops, repeat the same command with `--resume path/to/evaluation.json`.
Finished attempts are kept and the interrupted one starts again, counted in `restarts`.
Resuming is refused if the model, code, packages, cases or limits changed. If the local
server stops answering, the evaluation stops instead of failing every remaining attempt.

The artifact records the model digest, quantization, context size and Ollama version,
because a tag such as `gpt-oss:20b` can later point to different weights. Local results
describe that model on that machine. They are not evidence about hosted models, and
`observed_cost_usd` of zero means no API charge, not that the run was free to operate.

`evals/heldout_cases.json` holds 12 tasks that no prompt was tuned on. They were first run on
31 December 2026, so they are no longer unseen. Any change prompted by those results needs
new held-out tasks for a fresh score.

## Reading failures

Each failed attempt has one automatic category:

| Category | Meaning |
|---|---|
| `provider` | Rate limit, overload or lost connection |
| `limit` | Model-call cap or timeout reached |
| `invalid_output` | Broken schema, malformed tool call, false number or invented citation |
| `skipped_backtest` | Accepted a supported task and used tools, then refused without trying the backtest |
| `wrong_decision` | Refused a supported task, or ran an unsupported one |
| `wrong_parameters` | Completed with a different configuration from the one requested |
| `failed_check` | Another automatic check failed |
| `harness` | An unexpected exception, likely a bug here |

A skipped backtest is saved as a refusal, and its stated reason can be false. Neither
design gets a retry for it, so the evaluation measures how often it happens.

These are a first sort, not a diagnosis. Read the trace before publishing a cause.
`task_comparison` counts each task once, by its pass rate, because three repeats of one
task are not three independent observations. Its sign test needs at least six differing
tasks, all favoring one side, to fall below 0.05.

## Before reporting a comparison

`quant-agents summarize path/to/evaluation.json` reports per-architecture pass
counts, failure statuses, median/p95 recorded latency, usage coverage, and correction
frequency. Failed attempts remain in the pass-rate denominator. Missing tokens and
costs stay unknown; sums explicitly cover observed records only. The command refuses
scripted results presented as live evaluations. An interrupted artifact stays labeled
interrupted, and the summary does not imply statistical significance.

For a correction ablation, repeat the same case file, model, seed, trial count
and execution limits with `--no-review-repair`. Compare the recorded runtime
settings before interpreting differences. This disables only correction after a
failed review; the multi-agent workflow still contains its initial reviewer.

1. Freeze a separate 40–60-task held-out set before prompt tuning.
2. Label expected actions, parameter values, acceptable refusals, and supporting
   source IDs. Include missing evidence, contradictory notes, malformed outputs,
   unavailable APIs, and prompt injection inside retrieved material.
3. Pin the model, SDK, code revision, corpus, data, and tool implementations.
4. Use the harness's fresh databases, repeated trials, and randomized execution
   order. Hold model configuration and external context constant between runs;
   API drift and model nondeterminism remain possible confounders.
5. Score task completion, tool arguments and ordering, numerical correctness,
   citation entailment, unsupported claims, and appropriate abstention.
6. Publish per-case failures, aggregate uncertainty, median/p95 latency, and provider
   usage. Calculate dollar costs from recorded token categories and dated pricing;
   do not treat missing usage as zero or equate output tokens with total billed tokens.
7. Include a no-reviewer ablation and a single-agent baseline. Use the same model, data and tools when evaluating CrewAI alongside ADK.

The paired summary matches single-agent and multi-agent attempts by case ID and trial.
It counts both passing, both failing, and each architecture passing alone. Only complete
pairs contribute to the paired pass-rate difference. Interrupted or single-architecture
runs can leave unmatched attempts, which the summary lists separately.

A completed case must produce a verified live report and match the expected configuration and required tools. A refusal case must avoid execution and satisfy any required tool checks. It is not a proxy
for every quality dimension above. Citation IDs alone do not establish entailment.
Scripted fault-injection tests cover incorrect numbers and invented citations,
successful correction, exhaustion after one correction, and no re-execution during
correction. These establish control flow, not real-model correction success rates.

See the [cross-framework pilot](FRAMEWORK_PILOT.md) for the scored no-key comparison.
