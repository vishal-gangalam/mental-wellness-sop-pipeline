
from datetime import date

from models.enums import DocumentCategory
from models.schemas import EvidenceChunk
from rag.citation_validator import CitationValidator


def create_evidence(chunk_id):
    return EvidenceChunk(
        chunk_id=chunk_id,
        document_id="SYNTHETIC-DOC-001",
        document_title="Synthetic Institutional Reference",
        content="Fictional evidence for citation validation testing.",
        page_number=1,
        category=DocumentCategory.INSTITUTIONAL,
        version="1.0",
        publication_date=date(2026, 1, 1),
    )


def test_valid_citations_pass():
    validator = CitationValidator()

    evidence = [
        create_evidence("SYNTHETIC-001"),
        create_evidence("SYNTHETIC-002"),
    ]

    result = validator.validate(
        citation_ids=["SYNTHETIC-001", "SYNTHETIC-002"],
        evidence_chunks=evidence,
    )

    assert result.valid is True
    assert result.finding_count == 0


def test_unknown_citation_fails():
    validator = CitationValidator()

    evidence = [create_evidence("SYNTHETIC-001")]

    result = validator.validate(
        citation_ids=["SYNTHETIC-999"],
        evidence_chunks=evidence,
    )

    assert result.valid is False
    assert any(
        finding.code == "UNKNOWN_CITATION"
        for finding in result.findings
    )


def test_missing_citations_fail_by_default():
    validator = CitationValidator()

    result = validator.validate(
        citation_ids=[],
        evidence_chunks=[create_evidence("SYNTHETIC-001")],
    )

    assert result.valid is False
    assert result.findings[0].code == "MISSING_CITATIONS"


def test_missing_citations_can_be_allowed():
    validator = CitationValidator()

    result = validator.validate(
        citation_ids=[],
        evidence_chunks=[create_evidence("SYNTHETIC-001")],
        require_citations=False,
    )

    assert result.valid is True


def test_empty_citation_id_fails():
    validator = CitationValidator()

    result = validator.validate(
        citation_ids=[""],
        evidence_chunks=[create_evidence("SYNTHETIC-001")],
    )

    assert result.valid is False
    assert any(
        finding.code == "INVALID_CITATION_ID"
        for finding in result.findings
    )


def test_mixed_valid_and_unknown_citations_fail():
    validator = CitationValidator()

    evidence = [
        create_evidence("SYNTHETIC-001"),
        create_evidence("SYNTHETIC-002"),
    ]

    result = validator.validate(
        citation_ids=["SYNTHETIC-001", "SYNTHETIC-999"],
        evidence_chunks=evidence,
    )

    assert result.valid is False
    assert any(
        finding.code == "UNKNOWN_CITATION"
        for finding in result.findings
    )


def test_invalid_citation_format_fails():
    validator = CitationValidator()

    result = validator.validate(
        citation_ids="SYNTHETIC-001",
        evidence_chunks=[create_evidence("SYNTHETIC-001")],
    )

    assert result.valid is False
    assert result.findings[0].code == "INVALID_CITATION_FORMAT"


def test_empty_evidence_rejects_citations():
    validator = CitationValidator()

    result = validator.validate(
        citation_ids=["SYNTHETIC-001"],
        evidence_chunks=[],
    )

    assert result.valid is False
    assert result.findings[0].code == "UNKNOWN_CITATION"
