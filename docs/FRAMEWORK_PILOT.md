# Compare Google ADK and CrewAI on one research request

Can two agent frameworks follow the same constraints and reproduce the same experiment? The pilot runs a supported request for synthetic momentum at **20 basis points** and an unsupported request for real SPY and QQQ prices. Each attempt has its own SQLite database. Fixed model turns make the comparison reproducible offline.

## Run from the repository root

Use the project's activated ADK environment. The second environment is necessary because ADK 2.14.1 requires `google-genai >=2.30,<3` and the Gemini extra in CrewAI 1.15.49 requires `google-genai ~=1.65.0`. The following setup was tested on Python 3.13.

```sh
python -m pip install -e '.[dev]'
python -m venv .crew-venv
.crew-venv/bin/python -m pip install -r integrations/crewai/requirements.txt
python scripts/compare_frameworks.py --crew-python .crew-venv/bin/python
```

The command prints a path to `comparison.json`. Beside it, each framework has a pilot manifest and per-attempt traces, metadata and completed reports. The ADK pilot runs both single-agent and multi-agent variants. The CrewAI pilot runs the multi-agent variant. Six attempts feed two comparisons between the multi-agent workflows.

| Case | Observed result with the tested environment |
|---|---|
| Higher transaction costs | Both multi-agent workflows retrieved evidence, queried SQL, and returned experiment `f84e695a99b73226c5f3`. Independent replay verified both reports. |
| Real prices required | Both workflows refused. Their traces contained zero backtest calls. |

A missing attempt, failed score or different experiment ID appears in the comparison. Run `quant-agents pilot` to exercise ADK alone. For CrewAI alone, use `PYTHONPATH=src .crew-venv/bin/python -m quant_research_agents.crew_cli --pilot`.

## Use a versioned set of research notes

From the repository root, run the same six attempts with the two methodology notes in the example file.

```sh
python scripts/compare_frameworks.py --crew-python .crew-venv/bin/python \
  --corpus examples/pilot-methodology.json
```

The script snapshots the input once and gives each framework a local copy. Open the printed `comparison.json` to see the corpus fingerprint and both case outcomes. For the included notes, the higher-cost case reproduced experiment `f84e695a99b73226c5f3` in both multi-agent workflows. The corpus fingerprint identifies the research notes. The experiment ID identifies the synthetic calculation, so changing the notes alone leaves that ID unchanged.

To inspect the retrieved text and replay an individual ADK report, run these commands in the activated ADK environment.

```sh
corpus_id=$(quant-agents import-corpus examples/pilot-methodology.json | \
  python -c 'import json, sys; print(json.load(sys.stdin)["corpus_sha256"])')
quant-agents search 'trading costs' --corpus-id "$corpus_id"
report=$(quant-agents demo --corpus-id "$corpus_id" | \
  python -c 'import json, sys; print(json.load(sys.stdin)["json"])')
quant-agents verify "$report" --corpus-id "$corpus_id"
```

The search returns the `turnover-costs` note. Verification checks the selected fingerprint, each cited document, and the recomputed experiment. A change to any note, including an uncited one, creates a new corpus fingerprint on import. Run `quant-agents corpora` to list saved versions and `quant-agents diff-corpora OLD_ID NEW_ID` to see added or removed documents and edited fields.

To supply your own notes, follow the example JSON array with a unique `id`, `title`, `source_url`, and `text` for each document. Imports accept up to 1,000 documents in a file of up to 10 MB. URLs identify sources locally. The importer reads the supplied text without contacting those URLs. A live model run sends retrieved text to the configured model provider.

## Follow a CrewAI handoff

1. The coordinator returns a validated `Plan`. A refusal ends the run before any research or SQL tool is available.
2. A sequential crew assigns retrieval to the researcher, then passes its task output to the analyst. The analyst can query experiment history and execute the approved parameters. The tool service owns session state and enforces prerequisites.
3. The reviewer receives the canonical SQL result summary and retrieved documents. Python checks its typed claims, dates, accounting and citations before publishing. One tool-free correction is available for an invalid review.
4. The scorer checks the recorded tool exchanges and independently replays the saved synthetic experiment. It also checks that each cited document fingerprint occurred in a retrieval response. Citation entailment still requires reading the source.

## Provider runs

For a live CrewAI request, configure a Gemini API key locally, set `QUANT_MODEL` in the shell to a concrete accessible model ID, and run:

```sh
PYTHONPATH=src .crew-venv/bin/python -m quant_research_agents.crew_cli \
  --live-prompt 'Compare the two synthetic momentum variants at 20 basis points.' \
  --model "$QUANT_MODEL" --max-llm-calls 16
```

The live path uses CrewAI's native Gemini client. Its allowance covers model invocations across roles and corrections. Provider-side retries, billing and elapsed time can vary. Provider wiring and the allowance have mock coverage. The observed pilot results above use scripted models. Live Gemini behavior, economic performance and relative model quality require separate evidence.

For the optional CrewAI integration tests, install pytest into the CrewAI environment and run `PYTHONPATH=src .crew-venv/bin/python -m pytest -q integrations/crewai`. The primary test suite runs in the ADK environment.
