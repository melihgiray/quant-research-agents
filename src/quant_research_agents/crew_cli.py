"""Entry point for the independent CrewAI environment."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("workspace/crew"))
    parser.add_argument(
        "--case", choices=["higher-cost", "real-data-required"], default="higher-cost"
    )
    args = parser.parse_args()
    # Configure local storage before importing the framework.
    os.environ.setdefault("CREWAI_STORAGE_DIR", str((args.workspace / ".crew").resolve()))
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    from .crew_backend import run_crew
    from .crew_fixture import CrewFixture

    prompts = {
        "higher-cost": "Compare synthetic momentum at 20 basis points.",
        "real-data-required": "Use real SPY and QQQ prices.",
    }
    result = run_crew(
        prompts[args.case],
        args.workspace,
        lambda role: CrewFixture(role, args.case),
        mode="scripted",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
