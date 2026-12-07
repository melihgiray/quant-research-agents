"""Entry point for the independent CrewAI environment."""

import argparse
import asyncio
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("workspace/crew"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--pilot", action="store_true", help="Score the two public cases offline"
    )
    selection.add_argument(
        "--live-prompt", help="Run this request using the configured Gemini account"
    )
    parser.add_argument("--corpus-id", help="Use a registered methodology corpus")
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
    from .catalog import pilot_cases
    from .corpus_registry import CorpusRegistry
    from .crew_backend import run_crew
    from .crew_fixture import CrewFixture

    try:
        index = CorpusRegistry(args.workspace).load(args.corpus_id) if args.corpus_id else None
    except ValueError as error:
        parser.error(str(error))
    prompts = {case["id"]: case["prompt"] for case in pilot_cases()}
    if args.pilot:
        if args.corpus_id:
            parser.error("custom corpora are supported on individual runs")
        if args.model:
            parser.error("--model requires --live-prompt")
        from .pilot import run_pilot

        async def run(case, architecture, attempt):
            return await asyncio.to_thread(
                run_crew,
                case["prompt"],
                attempt,
                lambda role: CrewFixture(role, case["id"]),
                mode="scripted",
            )

        result = asyncio.run(run_pilot(args.workspace, "crewai", ("multi",), run))
        print(json.dumps(result, indent=2))
        return int(result["status"] != "passed")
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
            evidence_index=index,
        )
    else:
        if args.model:
            parser.error("--model requires --live-prompt")
        result = run_crew(
            prompts[args.case],
            args.workspace,
            lambda role: CrewFixture(role, args.case),
            evidence_index=index,
            mode="scripted",
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
