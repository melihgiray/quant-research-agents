"""Entry point for the independent CrewAI environment."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("workspace/crew"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--live-prompt", help="Run this request using the configured Gemini account"
    )
    parser.add_argument("--model", help="Gemini model ID for a live request")
    selection.add_argument(
        "--case", choices=["higher-cost", "real-data-required"], default="higher-cost"
    )
    parser.add_argument(
        "--max-llm-calls", type=int, default=16, help="Shared live model invocation allowance"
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
    if args.live_prompt:
        from dotenv import load_dotenv

        load_dotenv(Path.cwd() / ".env")
        if not args.model:
            parser.error("--live-prompt requires --model")
        result = run_crew(
            args.live_prompt,
            args.workspace,
            mode="live",
            model_name=args.model,
            max_llm_calls=args.max_llm_calls,
        )
    else:
        if args.model:
            parser.error("--model requires --live-prompt")
        result = run_crew(
            prompts[args.case],
            args.workspace,
            lambda role: CrewFixture(role, args.case),
            mode="scripted",
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
