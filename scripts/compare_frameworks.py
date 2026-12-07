"""Run both offline pilots with isolated interpreters and compare their artifacts."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from quant_research_agents.artifacts import write_json
from quant_research_agents.corpus_registry import CorpusRegistry
from quant_research_agents.pilot_comparison import compare_pilots

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--crew-python",
        type=Path,
        required=True,
        help="Python executable in the separate CrewAI environment",
    )
    parser.add_argument("--workspace", type=Path, default=Path("workspace/framework-comparisons"))
    parser.add_argument(
        "--corpus", type=Path, help="Run both pilots on this local JSON evidence corpus"
    )
    args = parser.parse_args()
    # Preserve a venv interpreter's symlink. Resolving it could select system Python.
    crew_python = args.crew_python.absolute()
    if not crew_python.is_file():
        parser.error("--crew-python must point to the CrewAI environment's Python executable")
    root = (args.workspace / uuid.uuid4().hex).resolve()
    root.mkdir(parents=True)
    manifests = {}
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "OTEL_SDK_DISABLED": "true",
        "CREWAI_TRACING_ENABLED": "false",
        "CREWAI_DISABLE_TELEMETRY": "true",
        "CREWAI_STORAGE_DIR": str(root / "crew-storage"),
    }
    commands = {
        "adk": [
            sys.executable,
            "-m",
            "quant_research_agents.cli",
            "--workspace",
            str(root / "adk"),
            "pilot",
        ],
        "crewai": [
            str(crew_python),
            "-m",
            "quant_research_agents.crew_cli",
            "--workspace",
            str(root / "crewai"),
            "--pilot",
        ],
    }
    if args.corpus is not None:
        adk_registry = CorpusRegistry(root / "adk")
        try:
            corpus_id = adk_registry.register(args.corpus).corpus_sha256
            # Import the snapshot so edits to the input cannot split the comparison.
            CorpusRegistry(root / "crewai").register(adk_registry.root / f"{corpus_id}.json")
        except (ValueError, OSError) as error:
            parser.error(f"cannot import comparison corpus: {error}")
        for command in commands.values():
            command.extend(["--corpus-id", corpus_id])
    for framework, command in commands.items():
        log = root / (framework + ".log")
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, env=env
            )
        paths = list((root / framework / "pilots").glob("*/pilot.json"))
        if len(paths) != 1:
            print(f"{framework} did not produce a pilot. Inspect {log}", file=sys.stderr)
            return 1
        manifests[framework] = json.loads(paths[0].read_text())
        if process.returncode and manifests[framework]["status"] != "failed":
            print(f"{framework} exited before completing the pilot. Inspect {log}", file=sys.stderr)
            return 1
    comparison = compare_pilots(manifests["adk"], manifests["crewai"])
    comparison["pilot_statuses"] = {key: value["status"] for key, value in manifests.items()}
    destination = root / "comparison.json"
    write_json(destination, comparison)
    print(json.dumps({"comparison": str(destination), **comparison}, indent=2))
    return int(
        not comparison["all_matched"] or any(v["status"] != "passed" for v in manifests.values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
