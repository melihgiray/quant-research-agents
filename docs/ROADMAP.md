# Roadmap

## Latest reassessment

The planned model-origin, trace-scoring and four-run ADK checkpoint changes are complete. Both architectures produced the same 20-basis-point experiment and refused the real-price request. CrewAI now completes the same two cases using the shared research operations and validator. Reproduce the six attempts with the [framework pilot](FRAMEWORK_PILOT.md).

The next decision depends on a live Gemini run. Pin a concrete model ID and use `quant-agents plan-evaluation --case-id higher-cost --case-id real-data-required` to preview the ADK schedule. Inspect the first failing handoff before expanding the case set. If both provider workflows pass on these cases, freeze new tasks for repeated comparisons.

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
- [x] Give both architectures the same plan guard and early refusal, with a recorded ablation.
- [ ] Measure the plan guard's live effect on pass rate, model calls and cost.
- [ ] Measure the correction step's live success rate, benefit, latency and cost.
- [x] Implement the CrewAI workflow and verify the same supported and refused cases offline.
- [ ] Exercise the live Gemini paths and evaluate a second provider on matched cases.
- [ ] Persist conversational sessions and test restart/recovery behavior.
- [ ] Deploy a small authenticated demonstration after local live behavior is verified.
