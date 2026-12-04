# Roadmap

## Next commits and the first reassessment

Starting point: commit 32 (`f718d21`). Both Google ADK architectures already run with scripted models, retrieve evidence, call Python and SQL, and replay verified reports. The open question for this portfolio is whether Gemini can complete a nondefault request and refuse an unsupported one. The current evaluation harness can already schedule both scenarios.

| Proposed commit | Change | Evidence required to close it |
| --- | --- | --- |
| 33 · Record model origin in each run | The runtime accepts an injected model factory even in live mode. Record whether execution used the configured provider, the scripted demo, or an injected model. Carry the origin into evaluation and summary artifacts. Mark older records with missing origin as unknown. | Run the same fixture through both injection and demo paths. Both must retain their correct labels, including on failure. Only the configured-provider path is eligible for a new live comparison. |
| 34 · Score tool execution against the saved experiment | The scorer currently checks tool names and replays the report. Use the existing event trace to additionally check that retrieval returned evidence and the SQL history read succeeded before the accepted backtest. Match its returned experiment ID and configuration to the saved report. Preserve unsuccessful calls for diagnosis. | A successful retry can pass. A failed call that merely has the expected name, a missing response, or a report from a different experiment cannot pass. A refusal must have no backtest call. |
| 35 · Exercise the same two cases across both ADK architectures | Build a no-key integration test around the existing `higher-cost` and `real-data-required` cases. Use scripted model turns, fresh SQLite stores, and the production runner, tools and validator. Keep integration outcomes identifiable in the output. | Both architectures produce a replayable 20-basis-point experiment for the supported case. Both refuse the real-price request without creating an experiment or a report. Include a failing trajectory to prove the scorer detects a broken handoff. |

**Stop after commit 35 and read the four traces.** If an offline check fails, capture the smallest failing case and repair the responsible component before extending the workflow. If the checks pass and Gemini is configured, run the identical four attempts against one concrete model version. Reuse the existing evaluator:

```sh
quant-agents plan-evaluation --case-id higher-cost --case-id real-data-required --trials 1 --seed 42
# When ready for provider calls, with QUANT_MODEL set to an accessible concrete model ID:
quant-agents evaluate --live --case-id higher-cost --case-id real-data-required --trials 1 --seed 42
```

The preview schedules four attempts with an allowance of 16 model calls and 180 seconds each. Preserve the outcome of every attempt, its model origin, the verified experiment ID where applicable, and the first failed step. Inspect the cited notes and interpretation manually. Four observations demonstrate behavior on these cases. A performance comparison needs repeated trials on separate held-out tasks.

### How to choose the following batch

| At the checkpoint | Next deliverable | Reassess when |
| --- | --- | --- |
| A Gemini run fails despite passing offline | Turn the first observed failure into a regression test. Fix that handoff, tool schema or review step and rerun the affected case with the same model and limits. | The original case passes or the trace identifies an external provider failure. Record unavailable credentials or quota separately from agent failures. |
| The pilot passes, or provider access is still unavailable and the offline paths pass | Build one CrewAI workflow for the same supported and refused requests. First prove a compatible optional install. Reuse the Python tools and validators behind thin framework adapters, then implement the research-to-analysis handoff and typed review. | A real CrewAI execution reads the same evidence, writes a SQL experiment matching ADK's ID for the same inputs, and returns a verified report. Keep its model origin visible. [CrewAI tasks](https://docs.crewai.com/en/concepts/tasks) · [CrewAI tools](https://docs.crewai.com/en/concepts/tools) |
| Both frameworks complete the same workflow | Add framework as an evaluation dimension separate from single/multi architecture. Hold the provider, model, cases, corpus, and limits fixed. Add a second provider as a separate comparison once the framework comparison works. | Results pair by framework, case and trial without conflating provider or missing attempts. |
| Traces show missing or irrelevant evidence | Label the missed queries, reserve unseen queries, and compare BM25 with the existing hybrid retriever using the same corpus. Inspect which citations support the resulting claims. | Ranking, abstention, latency and citation support justify a backend choice on unseen queries. |
| The workflow needs external context | Exercise one explicitly requested FRED series end to end. Record its source and observation dates and evaluate the unavailable-API path through the agent. | The report distinguishes current context from historical strategy inputs and explains a missing observation. |

For subsequent batches, record one observed gap, pick the smallest change with a measurable outcome, and run the same comparison again. Commit numbers after 35 depend on which branch the evidence supports.

## Milestone 1: executable foundation

- [x] Four Google ADK agents and a deterministic report finalizer.
- [x] Single-agent baseline using the same tools.
- [x] Synthetic experiment fixture with attributed upstream strategy functions.
- [x] Local BM25 evidence, SQL experiment records, optional FRED integration.
- [x] HTML/Markdown/JSON reports, traces and numerical checks.
- [x] Tests and a live development evaluation harness.
- [x] Credential-safe setup diagnostics and a one-command offline walkthrough.
- [x] Fingerprinted evidence, per-run provenance and offline report replay.
- [x] A labeled retrieval development set and failure-aware evaluation summaries.
- [x] Compatible-window SQL comparisons and configurable execution limits.
- [ ] Verify Gemini end to end with credentials and preserve a live trace.
- [ ] Verify FRED against its live API.

## Milestone 2: research data and retrieval

- [ ] Integrate the existing quant-retrieval hybrid pipeline behind the evidence API.
- [ ] Measure retrieval quality on methodology questions before switching defaults.
- [x] Register a local daily-price CSV with provenance and select it explicitly for a Python experiment.
- [ ] Wrap the full quant-research-system engine, including walk-forward splits and costs.
- [ ] Add point-in-time macro data only if it becomes a strategy input.

## Milestone 3: reliability and comparative evidence

- [ ] Freeze a held-out task set and publish repeated live evaluation results.
- [x] Add one bounded reviewer correction with fault-injection integration tests.
- [x] Isolate evaluation databases, shuffle trials, and retain failure artifacts.
- [ ] Measure the correction step's live success rate, benefit, latency and cost.
- [ ] Add a CrewAI implementation of the same workflow and another model provider.
- [ ] Persist conversational sessions and test restart/recovery behavior.
- [ ] Deploy a small authenticated demonstration after local live behavior is verified.
