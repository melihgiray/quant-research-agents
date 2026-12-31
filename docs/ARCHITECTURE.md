# Architecture

The first release answers one bounded request using real tools and either Gemini
or a clearly labeled scripted integration fixture. Both orchestration modes share
the tools, data, report schemas, and deterministic checks.

## Boundaries

1. `models.py`: Pydantic contracts and parameter bounds.
2. `agents.py`: ADK 2 `Workflow`, role instructions and finalization.
3. `tools.py`: model-facing operations, prerequisite checks, and session state.
4. `experiment.py`: deterministic calculations and provenance.
5. `store.py`: parameterized SQL, portable SQLite/PostgreSQL persistence.
6. `retrieval.py`: BM25 evidence retrieval over attributed local notes.
7. `prose.py`: rule-based checks on numbers and real-data claims in model prose.
8. `reporting.py`: numerical verification and inert HTML/Markdown/JSON exports.
9. `runtime.py`: isolated sessions, bounds, traces, and provider usage metadata.

## Why these choices

- **Explicit graph order:** the analyst needs retrieved evidence; the reviewer
  needs completed results. Parallel retrieval and history lookup can be tested
  later if latency measurements justify another workflow node.
- **Tools calculate; models interpret:** metrics are derived from saved return
  streams. The model cannot supply executable Python, filesystem paths, SQL, URLs,
  or a replacement dataset to the execution tool.
- **State carries authoritative evidence:** sibling agents’ tool messages are not
  assumed to be forwarded. The reviewer receives canonical result and evidence
  objects from session state, not just an analyst’s prose.
- **Handoffs repeat the request:** ADK gives an agent only the previous node's output as its
  user message. Two deterministic nodes add the original request and label the notes as
  evidence, at no model call.
- **Separate single-agent baseline:** identical functions and final checks make
  orchestration a measurable design choice, rather than an assumed improvement.
- **Equal guards in both architectures:** each session commits to one validated `Plan`
  before other tools run, and `run_backtest` must match it. The coordinator writes the
  plan in the multi-agent graph; the single agent calls `record_plan`. The plan is fixed
  before evidence or past results are seen, so they cannot influence the configuration.
  `--no-plan-guard` disables enforcement in both as a recorded ablation.
- **Refusals end at the coordinator:** a deterministic `plan_gate` node routes on the
  typed decision. It costs no model call. The trade-off is that no later agent can
  challenge a wrong refusal.
- **Small local corpus:** makes clone-and-run simple while preserving a real
  retrieval boundary for the existing hybrid retriever later.
- **SQL idempotency:** experiment identity hashes configuration, engine version,
  and dataset fingerprint. Identical executions share an experiment record;
  individual sessions have separate report directories and traces.

## Failure semantics

Invalid tool arguments return typed status messages so an agent can correct them
within its call budget. FRED has two bounded attempts. Gemini requests retry HTTP 429
and 503 up to three times inside the run timeout; an exhausted daily quota still fails.
Unsupported requests should produce explicit refusal; model adherence is a live evaluation target. Missing
execution results, invented citation IDs, and wrong structured numbers fail report
validation. The finalizer gives a tool-free correction agent one attempt with
canonical results, retrieved evidence, the previous review, and explicit feedback.
Only review-validation errors are retryable; inconsistent stored metrics, I/O errors,
and malformed output rejected before finalization by the SDK fail directly.
A second invalid review fails the run without a report. Both initial
architectures use this same optional correction step and record its usage. The
report's qualitative prose is not validated.

## Prose checks

- **Reject what cannot be traced.** Looking only for contradictions would need every
  number to be tied to a metric first, and a missed link would let an invented number
  through. Here a missed link causes a rejection, which the correction step can repair.
  The cost is false rejections of correct sentences.
- **Rules instead of a model judge.** Verification must run offline and give the same
  answer each time, and a judge can make the same mistakes as the model it grades. Rules
  miss paraphrase, so a judge could later be added as an advisory score, not a gate.
- **Removing numbers from prose** (or filling them from templates) would be stronger, but
  would change the report contract. The reviewer is instead told to prefer words.
- **One gate for saving and verifying.** Only cited notes can justify a number because
  saved reports keep only those. Otherwise a report could be saved and then fail `verify`.
- **Lenient attribution.** A variant mismatch is reported only when the wording is
  close and unambiguous. Unclear wording passes if the value itself is real.
- **Negation is scoped to a clause**, following the NegEx approach for clinical text.
  Phrases such as "not only" do not count as negation. Unusual sentence structure can
  still defeat it in either direction.

Development evaluations create a separate SQLite database per case, architecture,
and trial. They shuffle the schedule using a recorded seed, snapshot the cases and
their SHA-256, and checkpoint completed outcomes after every attempt. Exceptions
retain available run metadata; an interrupted evaluation retains previous outcomes.
This prevents accidental experiment-history leakage but does not make the visible
development cases a held-out benchmark.

CLI conversations use `InMemorySessionService`; persistent experiment records do
not imply resumable conversational state. The first version does not implement
durable background jobs or deployment authentication.

## Reproduction

`requirements-tested.txt` captures the development environment’s package versions.
Use it as a constraints file with the project install. ADK is explicitly pinned in
`pyproject.toml`. Model aliases can change; select a concrete provider model ID for
benchmarks, record that configuration, and retain run artifacts.

Each run records UTC creation time, package versions, source and corpus fingerprints,
and the checkout revision/dirty state when available. Wheel installations can have
no Git metadata; source fingerprints still identify the installed Python/JSON files.
Trace events retain their ADK identifiers and timestamps. Fingerprints identify
content; they do not prove source trustworthiness or sign an artifact.
