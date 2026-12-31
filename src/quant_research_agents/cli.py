import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from .archives import export_archive, import_archive
from .catalog import AGENT_CASES, RETRIEVAL_CASES
from .comparison import compare_experiments
from .corpus_registry import CorpusRegistry
from .dataset_registry import DatasetRegistry
from .datasets import inspect_dataset
from .diagnostics import diagnose
from .evaluation import evaluate, plan_evaluation
from .evaluation_summary import summarize_evaluation
from .local_research import save_registered
from .models import ExperimentConfig, RunLimits
from .providers import require_model_access, selected_model
from .retrieval import EvidenceIndex
from .retrieval_comparison import compare_retrieval
from .retrieval_evaluation import evaluate_retrieval
from .runtime import DEFAULT_REQUEST, run_research
from .store import ExperimentStore
from .sweeps import run_sweep
from .verification import replay_experiment, verify_report


def main() -> int:
    load_dotenv(Path.cwd() / ".env")
    parser = argparse.ArgumentParser(description="Reproducible research with Google ADK")
    parser.add_argument(
        "--workspace", type=Path, default=Path(os.getenv("QUANT_WORKSPACE", "workspace"))
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run scripted ADK and real tools without API keys")
    demo.add_argument("--architecture", choices=["multi", "single"], default="multi")
    live = commands.add_parser("run", help="Run Gemini; requires local credentials")
    live.add_argument("prompt", nargs="?", default=DEFAULT_REQUEST)
    live.add_argument("--architecture", choices=["multi", "single"], default="multi")
    history = commands.add_parser("history", help="Page through experiment records from SQL")
    history.add_argument("--limit", type=int, help="Page size, from 1 to 20")
    history.add_argument("--before", help="Continue after the previous next_cursor")
    commands.add_parser(
        "doctor", help="Check local setup without network calls or credential disclosure"
    )
    evaluation = commands.add_parser("evaluate", help="Run the live development evaluation set")
    evaluation.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Acknowledge that this makes real model calls, billable on hosted providers",
    )
    evaluation.add_argument(
        "--resume", type=Path, help="Continue an interrupted evaluation.json with the same options"
    )
    evaluation.add_argument("--cases", type=Path, default=AGENT_CASES)
    evaluation.add_argument("--trials", type=int, default=1, help="Repetitions per case, 1 to 20")
    evaluation.add_argument("--seed", type=int, default=42, help="Execution-order shuffle seed")
    preview = commands.add_parser(
        "plan-evaluation", help="Preview the exact evaluation schedule without model calls"
    )
    preview.add_argument("--cases", type=Path, default=AGENT_CASES)
    preview.add_argument("--trials", type=int, default=1)
    preview.add_argument("--seed", type=int, default=42)
    for selection in (preview, evaluation):
        selection.add_argument("--case-id", action="append")
        selection.add_argument("--architecture", choices=["single", "multi"], action="append")
    for options_parser in (demo, live, evaluation, preview):
        options_parser.add_argument("--corpus-id", help="Use a registered methodology corpus")
        options_parser.add_argument("--max-llm-calls", type=int, default=16)
        options_parser.add_argument("--timeout-seconds", type=float, default=180)
        options_parser.add_argument(
            "--no-review-repair",
            action="store_true",
            help="Disable the correction attempt for an ablation",
        )
        options_parser.add_argument(
            "--no-plan-guard",
            action="store_true",
            help="Stop enforcing the recorded plan in both architectures for an ablation",
        )
    retrieval = commands.add_parser(
        "evaluate-retrieval", help="Score retrieval without model calls"
    )
    retrieval.add_argument("--cases", type=Path, default=RETRIEVAL_CASES)
    retrieval.add_argument("--min-score", type=float, default=0)
    retrieval.add_argument("--k", type=int, default=3)
    retrieval.add_argument("--output", type=Path)
    verify = commands.add_parser(
        "verify", help="Verify a report and replay its synthetic experiment offline"
    )
    verify.add_argument("report", type=Path)
    verify.add_argument("--corpus-id", help="Verify against a saved evidence corpus")
    compare = commands.add_parser(
        "compare", help="Compare saved experiments with matching datasets and windows"
    )
    compare.add_argument("left_id")
    compare.add_argument("right_id")
    summarize = commands.add_parser(
        "summarize", help="Summarize live evaluations without hiding failures"
    )
    summarize.add_argument("evaluation", type=Path)
    summarize.add_argument("--output", type=Path)
    for name in ("export-experiments", "import-experiments"):
        archive = commands.add_parser(
            name, help="Transfer checked experiments using a JSON archive"
        )
        archive.add_argument("archive", type=Path)
    inspect = commands.add_parser(
        "inspect-dataset", help="Validate a local daily-price CSV offline"
    )
    inspect.add_argument("csv", type=Path)
    register = commands.add_parser(
        "import-dataset", help="Register local prices with explicit provenance"
    )
    register.add_argument("csv", type=Path)
    register.add_argument("--metadata", type=Path, required=True)
    commands.add_parser("datasets", help="List and verify registered datasets")
    backtest = commands.add_parser(
        "backtest", help="Run deterministic Python on an explicitly selected local dataset"
    )
    backtest.add_argument("--dataset", required=True)
    backtest.add_argument("--lookback", type=int, default=252)
    backtest.add_argument("--skip", type=int, default=21)
    backtest.add_argument("--rebalance", type=int, default=21)
    backtest.add_argument("--cost-bps", type=float, default=5)
    replay = commands.add_parser(
        "replay-experiment", help="Recompute a SQL experiment from its original registered dataset"
    )
    replay.add_argument("experiment_id")
    sweep = commands.add_parser("sweep", help="Run a bounded offline parameter sensitivity study")
    sweep.add_argument("--dataset", required=True)
    sweep.add_argument("--configs", type=Path, required=True)
    corpus = commands.add_parser(
        "inspect-corpus", help="Validate a local evidence corpus and report its fingerprint"
    )
    corpus.add_argument("corpus", type=Path)
    importer = commands.add_parser("import-corpus", help="Snapshot a local evidence corpus")
    importer.add_argument("corpus", type=Path)
    commands.add_parser("corpora", help="List and verify saved evidence corpora")
    diff = commands.add_parser(
        "diff-corpora", help="Show which evidence documents and fields changed"
    )
    diff.add_argument("left_id")
    diff.add_argument("right_id")
    search = commands.add_parser(
        "search", help="Inspect ranked evidence with optional ID and score filters"
    )
    search.add_argument("query")
    search.add_argument("--document-id", action="append")
    search.add_argument("--min-score", type=float, default=0)
    search.add_argument("--limit", type=int, default=3)
    retrieval_compare = commands.add_parser(
        "compare-retrieval", help="Compare retrieval settings on the same labeled queries"
    )
    retrieval_compare.add_argument("--cases", type=Path, default=RETRIEVAL_CASES)
    for reader in (search, retrieval, retrieval_compare):
        source = reader.add_mutually_exclusive_group()
        source.add_argument("--corpus", type=Path)
        source.add_argument("--corpus-id", help="Fingerprint returned by import-corpus")
    retrieval_compare.add_argument("--left-k", type=int, default=3)
    retrieval_compare.add_argument("--right-k", type=int, default=3)
    retrieval_compare.add_argument("--left-min-score", type=float, default=0)
    retrieval_compare.add_argument("--right-min-score", type=float, default=0)
    pilot = commands.add_parser("pilot", help="Run the four ADK integration attempts offline")
    pilot.add_argument("--corpus-id", help="Use a registered methodology corpus")
    pairs = commands.add_parser(
        "compare-pilots", help="Compare matching offline multi-agent cases across frameworks"
    )
    pairs.add_argument("left", type=Path)
    pairs.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        limits = (
            RunLimits(
                max_llm_calls=args.max_llm_calls,
                timeout_seconds=args.timeout_seconds,
                review_repair=not args.no_review_repair,
                plan_guard=not args.no_plan_guard,
            )
            if args.command in {"demo", "run", "evaluate", "plan-evaluation"}
            else None
        )
        registry = CorpusRegistry(args.workspace)
        index = None
        if getattr(args, "corpus_id", None):
            index = registry.load(args.corpus_id)
        elif getattr(args, "corpus", None) and args.command != "import-corpus":
            index = EvidenceIndex.from_file(args.corpus)
        if args.command == "compare-pilots":
            from .pilot_comparison import compare_pilots

            result = compare_pilots(
                json.loads(args.left.read_text()), json.loads(args.right.read_text())
            )
            print(json.dumps(result, indent=2))
            return int(not result["all_matched"])
        if args.command == "pilot":
            from .pilot import adk_pilot

            result = asyncio.run(adk_pilot(args.workspace, index))
            print(json.dumps(result, indent=2))
            return int(result["status"] != "passed")
        elif args.command == "plan-evaluation":
            result = plan_evaluation(
                args.cases, args.trials, args.seed, limits, args.case_id, args.architecture, index
            )
        elif args.command == "compare-retrieval":
            result = compare_retrieval(
                json.loads(args.cases.read_text()),
                index,
                left_k=args.left_k,
                right_k=args.right_k,
                left_min_score=args.left_min_score,
                right_min_score=args.right_min_score,
            )
        elif args.command == "search":
            index = index or EvidenceIndex()
            hits = index.search(
                args.query, args.limit, document_ids=args.document_id, min_score=args.min_score
            )
            result = {
                "status": "ok" if hits else "no_evidence",
                "corpus_sha256": index.corpus_sha256,
                "retriever": "bm25",
                "documents": hits,
            }
        elif args.command == "inspect-corpus":
            result = index.describe()
        elif args.command == "import-corpus":
            result = registry.register(args.corpus).describe()
        elif args.command == "diff-corpora":
            result = registry.compare(args.left_id, args.right_id)
        elif args.command == "corpora":
            result = registry.list()
        elif args.command == "sweep":
            if args.configs.stat().st_size > 100_000:
                raise ValueError("configuration file exceeds the 100 KB limit")
            result = run_sweep(
                args.workspace,
                args.dataset,
                json.loads(args.configs.read_text()),
                os.getenv("DATABASE_URL"),
            )
        elif args.command == "replay-experiment":
            saved = ExperimentStore(args.workspace, os.getenv("DATABASE_URL")).get(
                args.experiment_id
            )
            if saved is None:
                raise ValueError("experiment was not found")
            result = replay_experiment(saved, args.workspace)
        elif args.command == "backtest":
            result = save_registered(
                args.workspace,
                args.dataset,
                ExperimentConfig(
                    lookback=args.lookback,
                    skip=args.skip,
                    rebalance=args.rebalance,
                    cost_bps=args.cost_bps,
                ),
                os.getenv("DATABASE_URL"),
            )
        elif args.command == "import-dataset":
            result = DatasetRegistry(args.workspace).register(
                args.csv, json.loads(args.metadata.read_text())
            )
        elif args.command == "datasets":
            result = DatasetRegistry(args.workspace).list()
        elif args.command == "inspect-dataset":
            result = inspect_dataset(args.csv)
        elif args.command in {"export-experiments", "import-experiments"}:
            operation = export_archive if args.command == "export-experiments" else import_archive
            result = operation(
                ExperimentStore(args.workspace, os.getenv("DATABASE_URL")), args.archive
            )
        elif args.command == "summarize":
            result = summarize_evaluation(json.loads(args.evaluation.read_text()))
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "compare":
            result = compare_experiments(
                ExperimentStore(args.workspace, os.getenv("DATABASE_URL")),
                args.left_id,
                args.right_id,
            )
        elif args.command == "verify":
            result = verify_report(args.report, index)
        elif args.command == "evaluate-retrieval":
            result = evaluate_retrieval(
                json.loads(args.cases.read_text()),
                index=index,
                k=args.k,
                min_score=args.min_score,
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "doctor":
            result = diagnose(args.workspace)
        elif args.command == "history":
            store = ExperimentStore(args.workspace, os.getenv("DATABASE_URL"))
            if args.limit is None and args.before is None:
                result = store.recent()
            else:
                result = store.page(5 if args.limit is None else args.limit, args.before)
        elif args.command == "evaluate":
            require_model_access(selected_model())
            result = {
                "evaluation_file": str(
                    asyncio.run(
                        evaluate(
                            args.cases,
                            args.workspace,
                            trials=args.trials,
                            seed=args.seed,
                            limits=limits,
                            case_ids=args.case_id,
                            architectures=args.architecture,
                            evidence_index=index,
                            resume=args.resume,
                        )
                    )
                )
            }
        else:
            result = asyncio.run(
                run_research(
                    DEFAULT_REQUEST if args.command == "demo" else args.prompt,
                    args.workspace,
                    args.architecture,
                    "scripted" if args.command == "demo" else "live",
                    database_url=os.getenv("DATABASE_URL"),
                    evidence_index=index,
                    limits=limits,
                )
            )
        print(json.dumps(result, indent=2))
        return 0
    except ValueError as error:
        parser.exit(2, f"Configuration or validation error: {error}\n")
    except Exception as error:
        # Provider errors may contain URLs or credentials; write safe failure metadata.
        parser.exit(
            1,
            f"Run failed ({type(error).__name__}). Inspect workspace/runs/*/run.json "
            "and trace.jsonl. Check provider credentials and model access.\n",
        )


if __name__ == "__main__":
    raise SystemExit(main())
