
import pytest

from agents.approval_agent import HumanApprovalAgent
from models.enums import AuditDecision
from models.schemas import AuditReport, CriterionScore


@pytest.fixture
def approval_agent():
    return HumanApprovalAgent()


def create_audit_report(
    decision=AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL,
    hard_failures=None,
):
    return AuditReport(
        report_id="AUDIT-001",
        chapter_id="CH-01",
        criteria=[
            CriterionScore(
                criterion="Completeness",
                rating=4,
                maximum_marks=20,
            ),
            CriterionScore(
                criterion="Accuracy",
                rating=4,
                maximum_marks=20,
            ),
        ],
        total_score=90,
        decision=decision,
        hard_failures=hard_failures or [],
    )


def test_new_chapter_stays_pending(approval_agent):
    report = create_audit_report()

    result = approval_agent.record_decision(report)

    assert result.approval_status == "PENDING"
    assert result.export_authorized is False
    assert approval_agent.authorize_export(result) is False


def test_valid_human_approval_authorizes_export(approval_agent):
    report = create_audit_report()

    result = approval_agent.record_decision(
        audit_report=report,
        decision="approve",
        reviewer="Human Reviewer",
        comments="Reviewed and approved.",
    )

    assert result.approval_status == "APPROVED"
    assert result.reviewer == "Human Reviewer"
    assert result.export_authorized is True
    assert approval_agent.authorize_export(result) is True


def test_rejection_blocks_export(approval_agent):
    report = create_audit_report()

    result = approval_agent.record_decision(
        audit_report=report,
        decision="reject",
        reviewer="Human Reviewer",
        comments="Requires revision.",
    )

    assert result.approval_status == "REJECTED"
    assert result.export_authorized is False
    assert approval_agent.authorize_export(result) is False


def test_approval_without_reviewer_is_rejected(approval_agent):
    report = create_audit_report()

    with pytest.raises(ValueError, match="named human reviewer"):
        approval_agent.record_decision(
            audit_report=report,
            decision="approve",
        )


def test_rejection_without_reviewer_is_rejected(approval_agent):
    report = create_audit_report()

    with pytest.raises(ValueError, match="named human reviewer"):
        approval_agent.record_decision(
            audit_report=report,
            decision="reject",
        )


def test_failed_audit_cannot_be_approved(approval_agent):
    report = create_audit_report(
        decision=AuditDecision.REQUIRES_REVISION,
    )

    result = approval_agent.record_decision(
        audit_report=report,
        decision="approve",
        reviewer="Human Reviewer",
    )

    assert result.approval_status == "BLOCKED"
    assert result.export_authorized is False
    assert approval_agent.authorize_export(result) is False


def test_hard_failed_audit_cannot_be_approved(approval_agent):
    report = create_audit_report(
        decision=AuditDecision.HARD_FAIL,
        hard_failures=["Unsafe content detected."],
    )

    result = approval_agent.record_decision(
        audit_report=report,
        decision="approve",
        reviewer="Human Reviewer",
    )

    assert result.approval_status == "BLOCKED"
    assert result.export_authorized is False
    assert approval_agent.authorize_export(result) is False


def test_invalid_decision_is_rejected(approval_agent):
    report = create_audit_report()

    with pytest.raises(ValueError, match="decision must be"):
        approval_agent.record_decision(
            audit_report=report,
            decision="publish",
            reviewer="Human Reviewer",
        )


def test_empty_reviewer_is_rejected(approval_agent):
    report = create_audit_report()

    with pytest.raises(ValueError, match="reviewer must be"):
        approval_agent.record_decision(
            audit_report=report,
            decision="approve",
            reviewer="   ",
        )


def test_invalid_approval_result_cannot_authorize_export(
    approval_agent,
):
    with pytest.raises(TypeError, match="ApprovalResult"):
        approval_agent.authorize_export(None)
