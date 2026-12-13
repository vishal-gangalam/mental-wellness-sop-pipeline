
from datetime import datetime, timezone

import pytest

from agents.approval_agent import ApprovalResult
from agents.research_agent import ResearchResult
from agents.review_agent import ReviewResult
from audit.execution_store import ChapterExecutionStore
from models.enums import (
    AuditDecision,
    DocumentCategory,
    StageStatus,
)
from models.schemas import (
    AuditReport,
    ChapterPlan,
    CriterionScore,
    EvidenceChunk,
    SOPChapter,
)
from pipeline.sop_pipeline import ChapterExecution
from rag.retriever import RetrievedEvidence


@pytest.fixture
def sample_execution():
    """Create a completely synthetic chapter execution."""

    evidence = EvidenceChunk(
        chunk_id="synthetic-chunk-001",
        document_id="synthetic-doc-001",
        document_title="Synthetic Institutional Guidance",
        content="This is fictional supporting evidence for testing only.",
        source_url=None,
        page_number=1,
        section_heading="Synthetic Test Section",
        category=DocumentCategory.INSTITUTIONAL,
        version="1.0",
        publication_date=None,
    )

    plan = ChapterPlan(
        chapter_id="CH-01",
        title="Introduction and Scope",
        objective="Describe the purpose and scope of the fictional SOP.",
        key_contents=[
            "Purpose",
            "Scope",
            "Limitations",
        ],
        dependencies=[],
        sequence=1,
    )

    research_result = ResearchResult(
        chapter_id="CH-01",
        research_question="Synthetic research question",
        evidence=[
            RetrievedEvidence(
                evidence=evidence,
                distance=0.25,
            )
        ],
    )

    chapter = SOPChapter(
        chapter_id="CH-01",
        title="Introduction and Scope",
        objective="Describe the purpose and scope of the fictional SOP.",
        content="This is a synthetic draft for testing. It is not approved policy.",
        key_contents=["Purpose", "Scope", "Limitations"],
        dependencies=[],
        sequence=1,
        citation_ids=["synthetic-chunk-001"],
        status=StageStatus.COMPLETED,
    )

    review_result = ReviewResult(
        chapter_id="CH-01",
        summary="Synthetic review summary.",
        ratings={
            "completeness": 3,
            "clarity": 3,
            "safety": 2,
        },
        issues=[],
        recommendations=["Obtain human review."],
        safety_concerns=["Synthetic content requires human verification."],
        human_review_required=True,
    )

    audit_report = AuditReport(
        report_id="synthetic-report-001",
        chapter_id="CH-01",
        criteria=[
            CriterionScore(
                criterion="completeness",
                rating=3,
                maximum_marks=20,
            )
        ],
        total_score=15,
        decision=AuditDecision.REQUIRES_REVISION,
        hard_failures=[],
        recommendations=["Review synthetic content."],
    )

    approval = ApprovalResult(
        report_id="synthetic-report-001",
        chapter_id="CH-01",
        approval_status="PENDING",
        reviewer=None,
        comments="Awaiting human review.",
        export_authorized=False,
        decided_at=datetime.now(timezone.utc),
    )

    return ChapterExecution(
        plan=plan,
        research_result=research_result,
        chapter=chapter,
        review_result=review_result,
        audit_report=audit_report,
        approval=approval,
    )


def test_store_creates_storage_directory(tmp_path):
    storage = tmp_path / "execution_snapshots"

    store = ChapterExecutionStore(storage)

    assert storage.exists()
    assert storage.is_dir()
    assert store.list_saved_chapters() == []


def test_save_creates_chapter_snapshot(tmp_path, sample_execution):
    store = ChapterExecutionStore(tmp_path / "snapshots")

    path = store.save(sample_execution)

    assert path.exists()
    assert path.name == "CH-01.json"


def test_load_restores_complete_execution(tmp_path, sample_execution):
    store = ChapterExecutionStore(tmp_path / "snapshots")
    store.save(sample_execution)

    restored = store.load("CH-01")

    assert restored.plan.chapter_id == "CH-01"
    assert restored.chapter.title == sample_execution.chapter.title
    assert restored.chapter.content == sample_execution.chapter.content

    assert restored.research_result.evidence_count == 1
    assert (
        restored.research_result.evidence[0].evidence.chunk_id
        == "synthetic-chunk-001"
    )

    assert restored.review_result.summary == "Synthetic review summary."
    assert restored.audit_report.total_score == 15


def test_save_and_load_preserves_pending_approval(
    tmp_path, sample_execution
):
    store = ChapterExecutionStore(tmp_path / "snapshots")
    store.save(sample_execution)

    restored = store.load("CH-01")

    assert restored.approval.approval_status == "PENDING"
    assert restored.approval.reviewer is None
    assert restored.approval.export_authorized is False


def test_save_and_load_preserves_audit_decision(
    tmp_path, sample_execution
):
    store = ChapterExecutionStore(tmp_path / "snapshots")
    store.save(sample_execution)

    restored = store.load("CH-01")

    assert (
        restored.audit_report.decision
        == AuditDecision.REQUIRES_REVISION
    )


def test_load_missing_chapter_raises_error(tmp_path):
    store = ChapterExecutionStore(tmp_path / "snapshots")

    with pytest.raises(FileNotFoundError):
        store.load("CH-01")


def test_invalid_chapter_id_is_rejected(tmp_path):
    store = ChapterExecutionStore(tmp_path / "snapshots")

    with pytest.raises(ValueError):
        store.load("../invalid")


def test_corrupted_snapshot_is_rejected(tmp_path):
    store = ChapterExecutionStore(tmp_path / "snapshots")

    snapshot = tmp_path / "snapshots" / "CH-01.json"
    snapshot.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not restore"):
        store.load("CH-01")


def test_snapshot_with_wrong_chapter_id_is_rejected(
    tmp_path, sample_execution
):
    store = ChapterExecutionStore(tmp_path / "snapshots")
    store.save(sample_execution)

    snapshot = tmp_path / "snapshots" / "CH-01.json"
    import json

    data = json.loads(snapshot.read_text(encoding="utf-8"))
    data["chapter_id"] = "CH-02"

    snapshot.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="chapter ID"):
        store.load("CH-01")


def test_list_saved_chapters_returns_sorted_ids(
    tmp_path, sample_execution
):
    store = ChapterExecutionStore(tmp_path / "snapshots")
    store.save(sample_execution)

    (tmp_path / "snapshots" / "CH-03.json").write_text(
        "{}",
        encoding="utf-8",
    )
    (tmp_path / "snapshots" / "notes.json").write_text(
        "{}",
        encoding="utf-8",
    )

    assert store.list_saved_chapters() == ["CH-01", "CH-03"]
