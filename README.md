# Quant Research Agents

Google ADK and CrewAI workflows that retrieve methodology, inspect an experiment database,
run a controlled momentum comparison, and save a report whose structured
numerical claims are checked against the computed return streams.

**Status: working first milestone.** The no-key demo runs the actual ADK graph
with explicitly scripted model responses and real Python/SQL tools.
The included data is synthetic. There are no claims of investment performance.

**Live result:** on 12 held-out tasks with a local 20B model, 61 of 72 runs passed
(multi-agent 32 of 36, single-agent 29 of 36). The difference is too small to favor either
design (p = 0.625). [Results and every failure](docs/results/2026-12-31-gpt-oss-20b.md).
Gemini has only had a four-run smoke test, which passed on `gemini-3.5-flash-lite`.

For a complete local demonstration and a guide to explaining the implementation,
follow the [project walkthrough](docs/DEMO_GUIDE.md). Run
`python scripts/demo_portfolio.py` after installation to exercise both architectures,
verify their reports, score retrieval, and compare cost configurations without API keys.

The [framework comparison](docs/FRAMEWORK_PILOT.md) runs real ADK and CrewAI workflows with scripted model turns, scores their tool traces, and compares the experiment identities returned by both frameworks.

![Scripted demonstration report using synthetic data](docs/preview.png)

## Run the demonstration

Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
quant-agents demo
```

The command prints paths to an HTML report, Markdown report, and structured JSON.
Each run also writes a tool trace and execution metadata under `workspace/runs/`.
Experiments are stored in `workspace/experiments.sqlite3` by default. Repeating
the same configuration does not duplicate its experiment record.

Run `quant-agents verify path/to/report.json` to check a saved report offline.
It checks structured claims, numbers in the prose, and cited evidence against the
bundled methodology notes, then replays the synthetic experiment. For a registered
corpus, supply its fingerprint with `--corpus-id`. It cannot authenticate the author,
prove that retrieval occurred, validate external context, or judge qualitative
statements. See [what is and is not checked](#what-report-verification-checks).

```sh
quant-agents demo --architecture single
quant-agents doctor
quant-agents history
pytest -q
ruff check .
```

Use `quant-agents compare LEFT_ID RIGHT_ID` with IDs from history to compare
saved configurations. It recomputes metrics from stored returns and reports
parameter changes. Different datasets, engine versions or scoring windows return
an explicit `incomparable` result instead of a misleading metric difference.

`demo` follows one fixed script. It does not answer arbitrary questions and its
results are not an evaluation of LLM quality. [Sample report](docs/example-report.md).

## Use your own methodology notes

Both frameworks can retrieve from a versioned set of local JSON documents. Each completed report records the fingerprint of the full set and the content of its cited notes. To try this with two notes about execution timing and trading costs, follow the [custom corpus walkthrough](docs/FRAMEWORK_PILOT.md#use-a-versioned-set-of-research-notes).

## Research with a local dataset

Import a daily-price CSV with its source and license, run a Python experiment, and verify the result from the registered file. A worked example takes two cost configurations through SQL export, restore, and replay. [Local experiment walkthrough](docs/LOCAL_EXPERIMENTS.md).

## Run with Gemini

```sh
cp .env.example .env
# Set GOOGLE_API_KEY in .env locally.
quant-agents run "Compare baseline and volatility-scaled momentum on the bundled synthetic fixture with 5 basis points of costs. Cite methodology and save a report."
```

`QUANT_MODEL` defaults to `gemini-flash-latest`. Set it to an available concrete
model ID before collecting reproducible benchmarks. The CLI limits each request
to 16 model calls and 180 seconds; these are execution bounds, not a dollar budget.
Live requests use your provider account and may incur charges.

To use a local model through Ollama instead, with no key, set
`QUANT_MODEL=ollama_chat/<model>` and follow the
[local model steps](docs/EVALUATION.md#run-on-a-local-model). Tests cover that path
against a stand-in server; [real results](docs/results/2026-12-31-gpt-oss-20b.md) are recorded separately.

The CLI accepts `--max-llm-calls` (1–64), `--timeout-seconds` (1–3600), and
`--no-review-repair` and `--no-plan-guard` on `run`, `demo`, and `evaluate`. Defaults remain
16 calls, 180 seconds and one possible correction. Every run records the selected
settings. Disabling correction provides an ablation without changing the tools
or the final numerical checks. Disabling the plan guard lets either architecture run a
backtest that differs from its recorded plan, and counts how often that happens.

For the ADK development interface, run from the repository root:

```sh
adk web --max_llm_calls 16 agents
```

Select `research_copilot`. Use a new session for a new experiment. The development
interface runs the same graph with the command above's call limit. The CLI also
enforces the time limit and exports complete traces. Conversational sessions are in memory
in the CLI; the SQL experiment records and exported artifacts persist.

## Workflow

```mermaid
flowchart LR
    U[Research request] --> P[Coordinator: typed plan]
    P -->|Refuse| X[Recorded refusal]
    P -->|Execute| R[Researcher: retrieve evidence]
    R --> A[Analyst: SQL history and backtest]
    A --> V[Reviewer: typed claims and citations]
    V --> G[Python validation]
    G -->|Pass| O[HTML, Markdown and JSON report]
    G -->|Invalid review: once| C[Correction using canonical evidence]
    C --> G
```

The ADK 2 graph uses `Workflow` with explicit edges. Four `LlmAgent` nodes
coordinate through session state. A deterministic finalizer recomputes metrics
from saved returns, checks both variants’ numerical claims and the prose, and accepts only
retrieved citation IDs before writing a report. Invalid claims, prose or citation
IDs get one correction attempt with validation feedback and canonical evidence. The correction
agent has no tools and cannot change the experiment. A second invalid review fails
the run without publishing a report. Stored-data integrity errors and malformed
output rejected by the SDK are not eligible for this correction step.

The single-agent baseline uses the same retrieval, SQL, experiment, and validation
tools. It combines planning, execution, and review in one agent so the development
evaluation can compare orchestration choices. It records a plan through a tool and is held
to it by the same check as the multi-agent graph. See
[what the comparison controls for](docs/EVALUATION.md#is-single-versus-multi-a-fair-comparison). Both architectures use the same
optional correction step, which is recorded separately in run metadata.

## What report verification checks

The same checks run before a report is saved and again in `quant-agents verify`.
They read the reviewer's summary and limitations using fixed rules, not a model.

| Checked | Rule |
|---|---|
| Structured claims | Must equal metrics recomputed from the stored returns |
| Numbers written as digits | Must match a computed metric, a difference between variants, an experiment setting, or a number in a cited note. Anything else is rejected |
| Metric and variant | A true value attached to the wrong metric or variant is rejected when the sentence names it nearby |
| Rounding | Correct rounding passes if it stays within 10% of the value: 0.5859 may be 0.59 or 0.6, not 0.58 or 1 |
| Real-data claims | On a synthetic run, asserting real market data, named markets or tickers, or alpha is rejected. Disclaimers such as "not real ETF prices" pass |

| Not checked | Example that still passes |
|---|---|
| Comparisons without a number | "The baseline had the higher Sharpe" when it did not |
| Direction of a difference | "Higher by 0.069" when it was lower by 0.069 |
| Magnitudes in words | "Tripled the Sharpe". Only forms such as "three point two" and "five percent" are read as numbers |
| Distant attribution | "The Sharpe ratio of the baseline, at 0.586" when that is the other variant's value |
| Other qualitative claims | "Statistically significant", "ready for institutional capital" |
| Citation support | Whether a cited note backs the sentence |
| Markdown and HTML copies | `verify` reads only the JSON file |

`tests/test_prose.py` pins the first five gaps so that this list stays accurate.
Rejecting every untraceable number also rejects some correct sentences, such as the
shorthand "252/21 formation window". In the [live evaluation](docs/results/2026-12-31-gpt-oss-20b.md) it
also rejected correct negative values written with an en dash, which is a known bug.

## What is implemented

| Capability | First milestone |
|---|---|
| Google ADK and Gemini | Four-agent graph, single-agent baseline, typed plans and review output |
| Function calling | Retrieval, bounded SQL queries, deterministic backtest, optional FRED request |
| Retrieval | BM25 over five attributed methodology notes; unknown queries return no evidence |
| SQL | SQLite default and an optional PostgreSQL adapter; parameterized queries and idempotent writes |
| External API | FRED context with bounded retries, timeouts, and sanitized errors |
| Execution | Two momentum variants using attributed code from quant-research-system |
| Verification | Numerical checks on claims and prose, citation-ID checks, trace export, tests, and CI on pull requests |
| Evaluation | Eight development cases, isolated databases, shuffled order, repeated trials and failure artifacts; [one live local-model result](docs/results/2026-12-31-gpt-oss-20b.md) on 12 held-out tasks |

Retrieval is deliberately small in this release. The trained hybrid retriever from
[quant-retrieval](https://github.com/melihgiray/quant-retrieval) is not connected yet.
The momentum and regime-sizing functions are reused from
[quant-research-system](https://github.com/melihgiray/quant-research-system), with
a pinned revision and preserved MIT license in `src/quant_research_agents/_vendor/`.
The runner uses simplified flat-basis-point costs, not the full upstream engine.

## PostgreSQL and external context

SQLite needs no setup. For PostgreSQL:

```sh
python -m pip install -e ".[postgres]"
docker compose up -d db
# Add DATABASE_URL from .env.example to .env.
quant-agents demo
```

The Compose database is local development only and binds to localhost. Set
`TEST_POSTGRES_URL` to a disposable database to run the PostgreSQL integration test.
The local test suite skips it if no test database is configured.

## Continuous integration

[CI](.github/workflows/ci.yml) runs on pull requests and on pushes to `main`:

- **lint**: `ruff check` and `ruff format --check`.
- **adk + postgres**: the main test suite, the PostgreSQL integration test against a
  PostgreSQL 16 service (the job fails if that test is skipped), and the offline demo.
- **crewai**: the CrewAI tests in their own environment, because CrewAI and ADK need
  incompatible `google-genai` versions.

CI uses no API keys and makes no live model calls. A green check shows that the code
and the scripted workflows behave as expected; it says nothing about live model quality.

Set `FRED_API_KEY` in `.env` to enable `fetch_macro_context`. The allowed series
are `VIXCLS`, `DGS10`, and `FEDFUNDS`. Current observations provide optional report
context only: they never enter historical strategy calculations. Missing credentials
and unavailable APIs produce explicit tool statuses, not fabricated observations.

## Evaluate the agents

```sh
quant-agents plan-evaluation --case-id default-comparison --trials 2
quant-agents evaluate --live --cases evals/cases.json
# Optional repeated trials (48 live runs for the eight supplied cases):
quant-agents evaluate --live --trials 3 --seed 42
```

This makes live model calls for both architectures. The eight cases are a
development set, not a held-out benchmark. They check requested parameters,
tool use, supported execution, and refusal of unsupported requests. Manually
review citation entailment, interpretation, and traces. Every attempt gets a fresh
SQLite database, including when `DATABASE_URL` is set. Execution order is shuffled
using the recorded seed; results are checkpointed after every attempt. Failed runs
retain their metadata and traces. Token usage is
recorded when the provider supplies it; unavailable usage and uncomputed dollar
cost remain `null`, never zero. See [evaluation protocol](docs/EVALUATION.md).

## Limitations and next steps

- The synthetic prices and simplified execution model demonstrate engineering,
  not economic evidence. See [methodology](docs/METHODOLOGY.md).
- Citation validation confirms source IDs were retrieved. It does not prove that
  a source supports every sentence. Qualitative interpretation remains unchecked model output.
- Gemini has not been evaluated beyond a four-run smoke test. Live FRED access has not been
  verified; its failure paths use mocked HTTP tests.
- Known bugs from the live evaluation: the multi-agent planner cannot refuse impossible
  windows, and the prose checker misreads negative numbers written with an en dash.
- Full hybrid retrieval, a bundled market-data feed, the original walk-forward engine,
  persistent conversational sessions and a second LLM provider are planned.
- Current requests are one experiment per session; no live trading or arbitrary
  SQL/code execution is exposed to the model.

[Architecture and decisions](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md)

## References

- [Google ADK](https://adk.dev/)
- [ADK structured outputs](https://adk.dev/agents/llm-agents/)
- [ADK evaluation](https://adk.dev/evaluate/)
- [FRED observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html)

MIT licensed. Upstream notices are preserved alongside reused code.
