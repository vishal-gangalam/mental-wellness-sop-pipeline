
from dataclasses import dataclass
from datetime import datetime, timezone

from models.enums import AuditDecision
from models.schemas import AuditReport


@dataclass
class ApprovalResult:
    report_id: str
    chapter_id: str
    approval_status: str
    reviewer: str | None
    comments: str
    export_authorized: bool
    decided_at: datetime

    @property
    def is_pending(self) -> bool:
        return self.approval_status == "PENDING"


class HumanApprovalAgent:
    """
    Enforces human approval before an SOP chapter can be exported.

    AI-generated decisions cannot authorize publication.
    """

    VALID_DECISIONS = {"pending", "approve", "reject"}

    def record_decision(
        self,
        audit_report: AuditReport,
        decision: str = "pending",
        reviewer: str | None = None,
        comments: str = "",
    ) -> ApprovalResult:

        if not isinstance(audit_report, AuditReport):
            raise TypeError("audit_report must be an AuditReport")

        if decision not in self.VALID_DECISIONS:
            raise ValueError(
                "decision must be 'pending', 'approve', or 'reject'"
            )

        if not isinstance(comments, str):
            raise TypeError("comments must be a string")

        if reviewer is not None:
            if not isinstance(reviewer, str) or not reviewer.strip():
                raise ValueError("reviewer must be a non-empty string")

        status = "PENDING"
        export_authorized = False

        if decision in {"approve", "reject"}:
            if reviewer is None:
                raise ValueError(
                    "A named human reviewer is required for a decision"
                )

        if decision == "reject":
            status = "REJECTED"

        elif decision == "approve":
            if (
                audit_report.decision
                == AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL
                and not audit_report.hard_failures
            ):
                status = "APPROVED"
                export_authorized = True
            else:
                status = "BLOCKED"
                export_authorized = False

                comments = (
                    comments + " "
                    + "Approval blocked: audit report is not eligible "
                    "for human approval."
                ).strip()

        return ApprovalResult(
            report_id=audit_report.report_id,
            chapter_id=audit_report.chapter_id,
            approval_status=status,
            reviewer=reviewer.strip() if reviewer else None,
            comments=comments.strip(),
            export_authorized=export_authorized,
            decided_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def authorize_export(
        approval_result: ApprovalResult,
    ) -> bool:
        """
        Final export gate.

        Export is allowed only when a human approval result
        explicitly authorizes it.
        """

        if not isinstance(approval_result, ApprovalResult):
            raise TypeError(
                "approval_result must be an ApprovalResult"
            )

        return (
            approval_result.approval_status == "APPROVED"
            and approval_result.export_authorized is True
            and bool(approval_result.reviewer)
        )
