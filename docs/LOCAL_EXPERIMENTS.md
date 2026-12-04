# Replay a local dataset and restore its experiments

This walkthrough follows a price file from import through a SQL backup and restore. Run it from the repository root with the project environment active. It uses SQLite, generated prices, and a fresh temporary workspace. The ADK demo and Gemini workflow use the bundled fixture. Local dataset selection happens through the Python backtest command.

## Generate the inputs

```sh
export QUANT_WORKSPACE="$(mktemp -d)"
export DATABASE_URL=""
python - <<'PY'
import json
import os
from pathlib import Path
from quant_research_agents.data import demo_prices

root = Path(os.environ["QUANT_WORKSPACE"])
demo_prices().to_csv(root / "prices.csv", index_label="date")
metadata = {
    "name": "walkthrough",
    "source": "Bundled seeded price generator, exported as CSV",
    "license": "MIT",
    "adjustment": "unknown",
    "synthetic": True,
}
(root / "metadata.json").write_text(json.dumps(metadata))
(root / "configs.json").write_text(json.dumps([{"cost_bps": 5}, {"cost_bps": 20}]))
PY
```

For your own file, use a `date` header followed by 5–100 distinct asset columns. Dates must increase and use `YYYY-MM-DD`. Supply finite, positive prices for every cell. The import accepts 274–20,000 observations and files up to 10 MB. Experiments with a longer lookback can require more rows. Record the source, license, adjustment method and synthetic status that apply to your data.

## Run and replay

```sh
quant-agents inspect-dataset "$QUANT_WORKSPACE/prices.csv"
quant-agents import-dataset "$QUANT_WORKSPACE/prices.csv" --metadata "$QUANT_WORKSPACE/metadata.json" > "$QUANT_WORKSPACE/record.json"
dataset_id=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_id"])' "$QUANT_WORKSPACE/record.json")
quant-agents backtest --dataset "$dataset_id" --cost-bps 5 > "$QUANT_WORKSPACE/run.json"
experiment_id=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["experiment_id"])' "$QUANT_WORKSPACE/run.json")
quant-agents replay-experiment "$experiment_id"
quant-agents sweep --dataset "$dataset_id" --configs "$QUANT_WORKSPACE/configs.json"
```

Replay should return `verified`. It checks the stored source bytes, reconstructs the daily returns, and compares the resulting experiment with the SQL record. The sweep keeps each configuration and reports whether their evaluation windows match. Run `quant-agents history --limit 1` to see a page of results. Pass its `next_cursor` to `--before` for the next page when the cursor has a value.

## Restore into an empty database

```sh
quant-agents export-experiments "$QUANT_WORKSPACE/experiments.json"
quant-agents --workspace "$QUANT_WORKSPACE/restored" import-experiments "$QUANT_WORKSPACE/experiments.json"
quant-agents --workspace "$QUANT_WORKSPACE/restored" import-dataset "$QUANT_WORKSPACE/prices.csv" --metadata "$QUANT_WORKSPACE/metadata.json"
quant-agents --workspace "$QUANT_WORKSPACE/restored" replay-experiment "$experiment_id"
```

The archive holds the validated result rows, return series and provenance. To replay an imported dataset on another machine, also transfer the original CSV and metadata. Registering the identical inputs recreates the dataset ID. If an archive conflicts with an existing experiment, the database rolls back the entire import.
