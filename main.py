
"""Command-line interface for the Mental Wellness SOP Pipeline."""

import argparse
from pathlib import Path
from providers.factory import create_provider
from config.settings import (
    APP_NAME,
    APP_VERSION,
    KNOWLEDGE_BASE_DIR,
    MAX_RETRIES,
    OUTPUT_DIR,
    SUPPORTED_PROVIDERS,
)
import json
from pipeline.sop_pipeline import SOPPipeline
from rag.setup import initialize_rag
from audit.checkpoint_manager import CheckpointManager
from config.settings import RAG_TOP_K
from pipeline.chapter_catalog import get_chapter_catalog

def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="mental-wellness-sop",
        description=f"{APP_NAME} v{APP_VERSION}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "mode",
        choices=["generate", "audit", "both"],
        help="Operation to perform.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=KNOWLEDGE_BASE_DIR,
        help="Path to the knowledge base directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where generated outputs will be stored.",
    )

    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default="mock",
        help="LLM provider to use. Mock mode does not require an API key.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name for the selected provider.",
    )

    parser.add_argument(
        "--chapter",
        type=str,
        default=None,
        help="Optional chapter ID, for example CH-01.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previous run from its latest valid checkpoint.",
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=MAX_RETRIES,
        help="Maximum number of retries after a failed operation.",
    )

    return parser


def parse_args(argv=None):
    """Parse command-line arguments."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative.")

    return args




def build_pipeline_configuration(args) -> dict:
    """Build the effective configuration used for checkpoint validation."""

    return {
        "provider": args.provider,
        "model": args.model,
        "top_k": RAG_TOP_K,
        "max_retries": args.max_retries,
        "catalog_version": "1.0",
        "synthetic_data_only": True,
        "human_approval_required": True,
    }


def calculate_run_hashes(args) -> tuple[str, str]:
    """Calculate input and configuration hashes."""

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input path does not exist: {args.input}"
        )

    input_hash = CheckpointManager.compute_path_hash(args.input)

    configuration = build_pipeline_configuration(args)

    configuration_hash = (
        CheckpointManager.compute_configuration_hash(configuration)
    )

    return input_hash, configuration_hash


def get_checkpoint_manager(args) -> CheckpointManager:
    """Return the checkpoint manager for the current output directory."""

    checkpoint_path = args.output / "pipeline_checkpoint.json"

    return CheckpointManager(checkpoint_path)



def execute_pipeline(args, provider) -> int:
    """Initialize RAG and execute the SOP workflow."""

    if args.mode == "audit":
        raise NotImplementedError(
            "Standalone audit mode is not implemented yet. "
            "The current pipeline audits chapters during generation."
        )

    if args.chapter and args.resume:
        raise ValueError(
            "Single-chapter execution cannot use full-pipeline resume."
        )

    print("\n[1/4] Initializing RAG knowledge base...")

    rag = initialize_rag(
        knowledge_base_dir=args.input,
        persist_directory=args.output / "chroma_db",
    )

    print(f"Files processed : {rag.files_processed}")
    print(f"Chunks indexed  : {rag.chunks_indexed}")
    print(f"Database records: {rag.vector_store.count()}")

    print("\n[2/4] Initializing SOP pipeline...")

    pipeline = SOPPipeline(
        provider=provider,
        retriever=rag.retriever,
        top_k=RAG_TOP_K,
    )

    print("\n[3/4] Executing chapter workflow...")

    if args.chapter:
        catalog = get_chapter_catalog()

        selected_plan = next(
            (
                plan for plan in catalog
                if plan.chapter_id == args.chapter
            ),
            None,
        )

        if selected_plan is None:
            raise ValueError(
                f"Unknown chapter ID: {args.chapter}"
            )

        results = [
            pipeline.run_chapter(selected_plan)
        ]

    else:
        input_hash, configuration_hash = calculate_run_hashes(args)

        checkpoint_manager = get_checkpoint_manager(args)

        results = pipeline.run_all(
            checkpoint_manager=checkpoint_manager,
            input_hash=input_hash,
            configuration_hash=configuration_hash,
            resume=args.resume,
        )

    print("\n[4/4] Workflow summary")

    summary = pipeline.summary()

    print(f"Chapters processed: {summary['chapters_processed']}")

    for item in summary["chapters"]:
        print(
            f"\n{item['chapter_id']} - {item['title']}"
            f"\n  Score: {item['score']}"
            f"\n  Audit: {item['audit_decision']}"
            f"\n  Approval: {item['approval_status']}"
            f"\n  Export authorized: {item['export_authorized']}"
        )

    print("\nHuman approval is required before export.")
    print("No SOP files have been published.")

    return 0


def main(argv=None) -> int:
    """Application entry point."""

    args = parse_args(argv)

    print(f"\n{'=' * 60}")
    print(f"  {APP_NAME} v{APP_VERSION}")
    print(f"{'=' * 60}")
    print(f"Mode       : {args.mode}")
    print(f"Input      : {args.input}")
    print(f"Output     : {args.output}")
    print(f"Provider   : {args.provider}")
    print(f"Model      : {args.model or 'Provider default'}")
    print(f"Chapter    : {args.chapter or 'All chapters'}")
    print(f"Resume     : {args.resume}")
    print(f"Max retries: {args.max_retries}")
    print(f"{'=' * 60}\n")

    try:
        provider = create_provider(
            provider_name=args.provider,
            model=args.model,
            max_retries=args.max_retries,
        )

        print(
            f"Provider initialized successfully: "
            f"{provider.provider_name}"
        )

        if provider.is_mock:
            print("Running in deterministic mock mode.")
        else:
            print(f"Using model: {provider.model}")

        return execute_pipeline(args, provider)

    except (ValueError, RuntimeError) as error:
        print(f"\nERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
