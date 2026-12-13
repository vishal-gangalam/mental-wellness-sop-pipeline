
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import main
from providers.mock_provider import MockProvider


class SyntheticRetriever:
    def search(self, query, top_k=5, category=None):
        from datetime import date

        from models.enums import DocumentCategory
        from models.schemas import EvidenceChunk
        from rag.retriever import RetrievedEvidence

        evidence = EvidenceChunk(
            chunk_id="SYNTHETIC-001",
            document_id="SYNTHETIC-DOC-001",
            document_title="Synthetic Institutional Reference",
            content=(
                "Fictional reference material for testing the SOP pipeline. "
                "It does not represent approved institutional policy."
            ),
            page_number=1,
            category=DocumentCategory.INSTITUTIONAL,
            version="1.0",
            publication_date=date(2026, 1, 1),
        )

        return [RetrievedEvidence(evidence=evidence, distance=0.1)]


def test_cli_full_run_and_resume(tmp_path, monkeypatch):
    # Create a temporary synthetic knowledge base.
    input_dir = tmp_path / "knowledge_base"
    input_dir.mkdir()

    (input_dir / "synthetic_reference.txt").write_text(
        "Synthetic testing reference. Not an actual institutional policy.",
        encoding="utf-8",
    )

    output_dir = tmp_path / "output"

    # Replace real RAG initialization with our synthetic retriever.
    monkeypatch.setattr(
    main,
    "initialize_rag",
    lambda knowledge_base_dir, persist_directory: SimpleNamespace(
        retriever=SyntheticRetriever(),
        vector_store=SimpleNamespace(count=lambda: 1),
        files_processed=1,
        chunks_indexed=1,
    ),
)

    args = Namespace(
        mode="generate",
        input=input_dir,
        output=output_dir,
        provider="mock",
        model=None,
        chapter=None,
        resume=False,
        max_retries=2,
    )

    provider = MockProvider()

    # First execution: process all chapters and save checkpoints.
    main.execute_pipeline(args, provider)

    checkpoint_path = output_dir / "pipeline_checkpoint.json"
    snapshots_dir = output_dir / "chapter_executions"

    assert checkpoint_path.exists()
    assert snapshots_dir.exists()

    saved_snapshots = list(snapshots_dir.glob("*.json"))
    assert len(saved_snapshots) == 10

    # Second execution: resume from the completed checkpoint.
    args.resume = True

    main.execute_pipeline(args, provider)

    # The checkpoint and all ten chapter snapshots must remain available.
    assert checkpoint_path.exists()
    assert len(list(snapshots_dir.glob("*.json"))) == 10
