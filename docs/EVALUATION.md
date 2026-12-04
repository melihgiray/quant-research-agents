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
No live benchmark scores are recorded yet.

`evals/cases.json` contains eight visible development cases. The harness runs both
architectures and writes every outcome, failed run, elapsed time, observed token
usage, and automatic checks to a JSON artifact. A model invocation is live only
when `mode` is `live`; scripted runs must never be included in quality comparisons.
Use `--trials 3 --seed 42` to repeat each case three times in a reproducibly shuffled
order. Every attempt uses its own SQLite database regardless of `DATABASE_URL`.
The artifact includes a snapshot and fingerprint of the cases, package versions,
trial numbers, execution order, and reviewer correction counts. Results are saved
after each attempt, so interrupted evaluations retain completed outcomes.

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
