
from datetime import date
from pathlib import Path

import pytest

from config.settings import KNOWLEDGE_BASE_DIR
from ingestion.ingestion_pipeline import DocumentIngestionPipeline
from models.enums import DocumentCategory


@pytest.fixture(scope="module")
def ingestion_results():
    pipeline = DocumentIngestionPipeline(
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
        chunk_size=1000,
        overlap=150,
    )

    files = {
        "legal": "synthetic_legal_scope.txt",
        "public_health": "synthetic_wellness_principles.txt",
        "institutional": "synthetic_college_framework.txt",
        "templates": "synthetic_sop_template.txt",
    }

    expected_categories = {
        "legal": DocumentCategory.LEGAL,
        "public_health": DocumentCategory.PUBLIC_HEALTH,
        "institutional": DocumentCategory.INSTITUTIONAL,
        "templates": DocumentCategory.TEMPLATE,
    }

    results = {}

    for folder, filename in files.items():
        file_path = KNOWLEDGE_BASE_DIR / folder / filename

        assert file_path.is_file(), f"Missing file: {file_path}"

        results[folder] = pipeline.ingest_file(
            file_path=file_path,
            version="1.0",
            publication_date=date(2026, 12, 12),
        )

        assert len(results[folder]) > 0

        for chunk in results[folder]:
            assert chunk.category == expected_categories[folder]
            assert chunk.document_id
            assert chunk.document_title
            assert chunk.chunk_id
            assert chunk.content.strip()
            assert chunk.page_number >= 1
            assert chunk.version == "1.0"
            assert chunk.publication_date == date(2026, 12, 12)

    return results


def test_all_four_categories_are_ingested(ingestion_results):
    assert set(ingestion_results.keys()) == {
        "legal",
        "public_health",
        "institutional",
        "templates",
    }


def test_every_document_produces_evidence(ingestion_results):
    for chunks in ingestion_results.values():
        assert len(chunks) >= 1


def test_legal_category_metadata(ingestion_results):
    chunks = ingestion_results["legal"]

    assert all(
        chunk.category == DocumentCategory.LEGAL
        for chunk in chunks
    )


def test_public_health_category_metadata(ingestion_results):
    chunks = ingestion_results["public_health"]

    assert all(
        chunk.category == DocumentCategory.PUBLIC_HEALTH
        for chunk in chunks
    )


def test_institutional_category_metadata(ingestion_results):
    chunks = ingestion_results["institutional"]

    assert all(
        chunk.category == DocumentCategory.INSTITUTIONAL
        for chunk in chunks
    )


def test_template_category_metadata(ingestion_results):
    chunks = ingestion_results["templates"]

    assert all(
        chunk.category == DocumentCategory.TEMPLATE
        for chunk in chunks
    )


def test_chunk_ids_are_unique(ingestion_results):
    all_ids = [
        chunk.chunk_id
        for chunks in ingestion_results.values()
        for chunk in chunks
    ]

    assert len(all_ids) == len(set(all_ids))


def test_chunks_have_valid_content(ingestion_results):
    for chunks in ingestion_results.values():
        for chunk in chunks:
            assert len(chunk.content.strip()) > 0
            assert "\r\n\r\n\r\n" not in chunk.content


def test_evidence_has_no_fabricated_source_url(ingestion_results):
    for chunks in ingestion_results.values():
        for chunk in chunks:
            assert chunk.source_url is None


def test_documents_have_stable_document_ids(ingestion_results):
    for chunks in ingestion_results.values():
        document_ids = {chunk.document_id for chunk in chunks}
        assert len(document_ids) == 1
