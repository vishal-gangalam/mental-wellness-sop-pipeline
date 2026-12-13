
import json

import pytest

from agents.approval_agent import HumanApprovalAgent
from exporters.sop_exporter import SOPExporter
from models.enums import AuditDecision, StageStatus
from models.schemas import AuditReport, CriterionScore, SOPChapter


def create_chapter(chapter_id="CH-01", sequence=1):
    return SOPChapter(
        chapter_id=chapter_id,
        title="Synthetic Test Chapter",
        objective="Test the human approval and export workflow.",
        content="This is fictional test content, not institutional policy.",
        key_contents=["Synthetic test item"],
        dependencies=[],
        sequence=sequence,
        citation_ids=["SYNTHETIC-001"],
        status=StageStatus.COMPLETED,
    )


def create_audit_report(chapter_id="CH-01"):
    return AuditReport(
        report_id=f"AUDIT-{chapter_id}",
        chapter_id=chapter_id,
        criteria=[
            CriterionScore(
                criterion="Completeness",
                rating=4,
                maximum_marks=20,
            )
        ],
        total_score=90,
        decision=AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL,
        hard_failures=[],
    )


def test_pending_approval_blocks_export(tmp_path):
    agent = HumanApprovalAgent()
    exporter = SOPExporter()

    chapter = create_chapter()
    pending = agent.record_decision(create_audit_report())

    with pytest.raises(PermissionError, match="valid human approval"):
        exporter.export([chapter], [pending], tmp_path)

    assert not (tmp_path / "mental_wellness_sop.md").exists()
    assert not (tmp_path / "mental_wellness_sop.json").exists()


def test_human_approval_allows_export(tmp_path):
    agent = HumanApprovalAgent()
    exporter = SOPExporter()

    chapter = create_chapter()
    approval = agent.record_decision(
        audit_report=create_audit_report(),
        decision="approve",
        reviewer="Authorized Human Reviewer",
        comments="Reviewed synthetic test chapter.",
    )

    result = exporter.export([chapter], [approval], tmp_path)

    assert result.chapter_count == 1
    assert (tmp_path / "mental_wellness_sop.md").exists()
    assert (tmp_path / "mental_wellness_sop.json").exists()

    exported = json.loads(
        (tmp_path / "mental_wellness_sop.json").read_text(
            encoding="utf-8"
        )
    )

    assert exported["document_status"] == "HUMAN_APPROVED"
    assert exported["chapter_count"] == 1
    assert exported["approvals"][0]["reviewer"] == (
        "Authorized Human Reviewer"
    )


def test_rejected_approval_blocks_export(tmp_path):
    agent = HumanApprovalAgent()
    exporter = SOPExporter()

    chapter = create_chapter()
    approval = agent.record_decision(
        audit_report=create_audit_report(),
        decision="reject",
        reviewer="Authorized Human Reviewer",
    )

    with pytest.raises(PermissionError, match="valid human approval"):
        exporter.export([chapter], [approval], tmp_path)


def test_missing_approval_record_blocks_export(tmp_path):
    exporter = SOPExporter()
    chapter = create_chapter()

    with pytest.raises(
        ValueError,
        match="Approval records must match",
    ):
        exporter.export([chapter], [], tmp_path)

    assert not (tmp_path / "mental_wellness_sop.md").exists()
    assert not (tmp_path / "mental_wellness_sop.json").exists()


def test_every_chapter_must_be_approved(tmp_path):
    agent = HumanApprovalAgent()
    exporter = SOPExporter()

    chapter_one = create_chapter("CH-01", 1)
    chapter_two = create_chapter("CH-02", 2)

    approval_one = agent.record_decision(
        create_audit_report("CH-01"),
        decision="approve",
        reviewer="Authorized Human Reviewer",
    )

    approval_two = agent.record_decision(
        create_audit_report("CH-02"),
        decision="pending",
    )

    with pytest.raises(PermissionError, match="valid human approval"):
        exporter.export(
            [chapter_one, chapter_two],
            [approval_one, approval_two],
            tmp_path,
        )

    assert not (tmp_path / "mental_wellness_sop.md").exists()
    assert not (tmp_path / "mental_wellness_sop.json").exists()
