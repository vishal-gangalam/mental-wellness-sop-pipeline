
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agents.approval_agent import ApprovalResult, HumanApprovalAgent
from agents.research_agent import ResearchResult
from agents.review_agent import ReviewResult
from audit.checkpoint_manager import CheckpointManager
from models.enums import (
    AuditDecision,
    DocumentCategory,
    PipelineStatus,
    StageStatus,
)
from models.schemas import (
    AuditReport,
    ChapterPlan,
    CriterionScore,
    EvidenceChunk,
    SOPChapter,
)
from pipeline.chapter_catalog import get_chapter_catalog
from pipeline.sop_pipeline import ChapterExecution, SOPPipeline
from rag.retriever import RetrievedEvidence
from providers.base import BaseLLMProvider

class FakeProvider(BaseLLMProvider):
    provider_name = "mock"

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> str:
        return '{"status": "synthetic test response"}'


class FakeRetriever:
    pass


def make_execution(plan: ChapterPlan) -> ChapterExecution:
    """Create a synthetic execution matching a catalog chapter."""

    evidence_id = f"synthetic-{plan.chapter_id}"

    evidence = EvidenceChunk(
        chunk_id=evidence_id,
        document_id="synthetic-document",
        document_title="Synthetic Test Guidance",
        content="Fictional evidence used exclusively for automated testing.",
        page_number=1,
        category=DocumentCategory.INSTITUTIONAL,
    )

    research = ResearchResult(
        chapter_id=plan.chapter_id,
        research_question=f"Synthetic research for {plan.chapter_id}",
        evidence=[
            RetrievedEvidence(
                evidence=evidence,
                distance=0.2,
            )
        ],
    )

    chapter = SOPChapter(
        chapter_id=plan.chapter_id,
        title=plan.title,
        objective=plan.objective,
        content="Synthetic draft. Not approved policy.",
        key_contents=plan.key_contents,
        dependencies=plan.dependencies,
        sequence=plan.sequence,
        citation_ids=[evidence_id],
        status=StageStatus.COMPLETED,
    )

    review = ReviewResult(
        chapter_id=plan.chapter_id,
        summary="Synthetic review.",
        ratings={
            "completeness": 3,
            "clarity": 3,
            "safety": 2,
        },
        issues=[],
        recommendations=["Obtain authorized human review."],
        safety_concerns=["Synthetic content requires verification."],
        human_review_required=True,
    )

    audit = AuditReport(
        report_id=f"report-{plan.chapter_id}",
        chapter_id=plan.chapter_id,
        criteria=[
            CriterionScore(
                criterion="completeness",
                rating=4,
                maximum_marks=20,
            )
        ],
        total_score=90,
        decision=AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL,
        hard_failures=[],
        recommendations=[],
    )

    approval = ApprovalResult(
        report_id=audit.report_id,
        chapter_id=plan.chapter_id,
        approval_status="PENDING",
        reviewer=None,
        comments="Awaiting human review.",
        export_authorized=False,
        decided_at=datetime.now(timezone.utc),
    )

    return ChapterExecution(
        plan=plan,
        research_result=research,
        chapter=chapter,
        review_result=review,
        audit_report=audit,
        approval=approval,
    )


def make_pipeline():
    return SOPPipeline(
        provider=FakeProvider(),
        retriever=FakeRetriever(),
        top_k=5,
    )



def install_fake_runner(pipeline, calls, fail_on=None):
    """Replace chapter execution with deterministic synthetic results."""

    def fake_run_chapter(
        catalog_plan,
        policy_flags=None,
        required_escalation_elements=None,
    ):
        chapter_id = catalog_plan.chapter_id
        calls.append(chapter_id)

        if chapter_id == fail_on:
            raise RuntimeError("Synthetic interruption for testing.")

        execution = make_execution(catalog_plan)

        # Match the behaviour of the real SOPPipeline.run_chapter().
        pipeline.executions[chapter_id] = execution

        return execution

    pipeline.run_chapter = fake_run_chapter



def run_with_checkpoint(
    pipeline,
    manager,
    input_hash="synthetic-input-hash",
    configuration_hash="synthetic-config-hash",
    resume=False,
):
    return pipeline.run_all(
        checkpoint_manager=manager,
        input_hash=input_hash,
        configuration_hash=configuration_hash,
        resume=resume,
    )


def test_checkpoint_saves_all_ten_chapters(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")
    pipeline = make_pipeline()
    calls = []

    install_fake_runner(pipeline, calls)

    results = run_with_checkpoint(pipeline, manager)

    checkpoint = manager.load()

    assert len(results) == 10
    assert len(calls) == 10
    assert checkpoint.current_chapter == "CH-10"
    assert checkpoint.completed_stage == "ALL_CHAPTERS_COMPLETED"
    assert checkpoint.status == PipelineStatus.COMPLETED

    snapshot_dir = Path(checkpoint.output_path)

    assert len(list(snapshot_dir.glob("CH-*.json"))) == 10


def test_resume_restores_completed_chapters_without_regeneration(
    tmp_path,
):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    first_pipeline = make_pipeline()
    first_calls = []
    install_fake_runner(first_pipeline, first_calls)

    run_with_checkpoint(first_pipeline, manager)

    resumed_pipeline = make_pipeline()
    resumed_calls = []
    install_fake_runner(resumed_pipeline, resumed_calls)

    results = run_with_checkpoint(
        resumed_pipeline,
        manager,
        resume=True,
    )

    assert len(results) == 10
    assert resumed_pipeline.summary()["chapters_processed"] == 10
    assert resumed_calls == []


def test_resume_rejects_changed_input_hash(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    pipeline = make_pipeline()
    install_fake_runner(pipeline, [])
    run_with_checkpoint(pipeline, manager)

    resumed_pipeline = make_pipeline()

    with pytest.raises(ValueError, match="Input hash mismatch"):
        run_with_checkpoint(
            resumed_pipeline,
            manager,
            input_hash="changed-input-hash",
            resume=True,
        )


def test_resume_rejects_changed_configuration_hash(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    pipeline = make_pipeline()
    install_fake_runner(pipeline, [])
    run_with_checkpoint(pipeline, manager)

    resumed_pipeline = make_pipeline()

    with pytest.raises(
        ValueError,
        match="Configuration hash mismatch",
    ):
        run_with_checkpoint(
            resumed_pipeline,
            manager,
            configuration_hash="changed-config-hash",
            resume=True,
        )


def test_resume_rejects_missing_chapter_snapshot(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    pipeline = make_pipeline()
    install_fake_runner(pipeline, [])
    run_with_checkpoint(pipeline, manager)

    checkpoint = manager.load()
    snapshot = Path(checkpoint.output_path) / "CH-02.json"
    snapshot.unlink()

    resumed_pipeline = make_pipeline()

    with pytest.raises(FileNotFoundError):
        run_with_checkpoint(
            resumed_pipeline,
            manager,
            resume=True,
        )


def test_interrupted_run_resumes_from_last_completed_chapter(
    tmp_path,
):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    first_pipeline = make_pipeline()
    first_calls = []

    install_fake_runner(
        first_pipeline,
        first_calls,
        fail_on="CH-04",
    )

    with pytest.raises(RuntimeError, match="Synthetic interruption"):
        run_with_checkpoint(first_pipeline, manager)

    checkpoint = manager.load()

    assert checkpoint.current_chapter == "CH-03"
    assert checkpoint.status == PipelineStatus.PARTIAL

    # Start with a fresh pipeline instance.
    resumed_pipeline = make_pipeline()
    resumed_calls = []

    install_fake_runner(resumed_pipeline, resumed_calls)

    results = run_with_checkpoint(
        resumed_pipeline,
        manager,
        resume=True,
    )

    assert len(results) == 10

    assert resumed_calls == [
        "CH-04",
        "CH-05",
        "CH-06",
        "CH-07",
        "CH-08",
        "CH-09",
        "CH-10",
    ]

    assert manager.load().status == PipelineStatus.COMPLETED


def test_restored_approvals_remain_pending(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    pipeline = make_pipeline()
    install_fake_runner(pipeline, [])
    run_with_checkpoint(pipeline, manager)

    resumed_pipeline = make_pipeline()

    results = run_with_checkpoint(
        resumed_pipeline,
        manager,
        resume=True,
    )

    for execution in results:
        assert execution.approval.approval_status == "PENDING"
        assert execution.approval.export_authorized is False

        assert (
            HumanApprovalAgent.authorize_export(
                execution.approval
            )
            is False
        )


def test_resume_rejects_provider_mismatch(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    pipeline = make_pipeline()
    install_fake_runner(pipeline, [])
    run_with_checkpoint(pipeline, manager)

    class DifferentProvider(BaseLLMProvider):
        provider_name = "groq"

        def generate(
            self,
            prompt: str,
            system_prompt: str | None = None,
            temperature: float = 0.2,
            max_tokens: int = 3000,
        ) -> str:
            return '{"status": "synthetic test response"}'

    resumed_pipeline = SOPPipeline(
        provider=DifferentProvider(),
        retriever=FakeRetriever(),
    )

    with pytest.raises(ValueError, match="Provider mismatch"):
        run_with_checkpoint(
            resumed_pipeline,
            manager,
            resume=True,
        )