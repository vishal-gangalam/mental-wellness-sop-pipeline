
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any


class ChapterExecutionStore:
    """Persist and restore complete chapter execution results."""

    SCHEMA_VERSION = 1

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_chapter_id(chapter_id: str) -> None:
        if not isinstance(chapter_id, str):
            raise TypeError("chapter_id must be a string.")

        if not re.fullmatch(r"CH-\d{2}", chapter_id):
            raise ValueError("Invalid chapter ID.")

    def _snapshot_path(self, chapter_id: str) -> Path:
        self._validate_chapter_id(chapter_id)
        return self.storage_dir / f"{chapter_id}.json"

    @staticmethod
    def _serialize_execution(execution: Any) -> dict:
        """Convert a ChapterExecution into JSON-compatible data."""

        from dataclasses import asdict

        plan = execution.plan
        research = execution.research_result
        chapter = execution.chapter
        review = execution.review_result
        audit = execution.audit_report
        approval = execution.approval

        return {
            "schema_version": ChapterExecutionStore.SCHEMA_VERSION,
            "chapter_id": chapter.chapter_id,
            "plan": plan.model_dump(mode="json"),
            "research_result": {
                "chapter_id": research.chapter_id,
                "research_question": research.research_question,
                "evidence": [
                    {
                        "evidence": item.evidence.model_dump(mode="json"),
                        "distance": item.distance,
                    }
                    for item in research.evidence
                ],
            },
            "chapter": chapter.model_dump(mode="json"),
            "review_result": asdict(review),
            "audit_report": audit.model_dump(mode="json"),
            "approval": {
                "report_id": approval.report_id,
                "chapter_id": approval.chapter_id,
                "approval_status": approval.approval_status,
                "reviewer": approval.reviewer,
                "comments": approval.comments,
                "export_authorized": approval.export_authorized,
                "decided_at": approval.decided_at.isoformat(),
            },
        }

    def save(self, execution: Any) -> Path:
        """Save one complete chapter execution atomically."""

        from pipeline.sop_pipeline import ChapterExecution

        if not isinstance(execution, ChapterExecution):
            raise TypeError("execution must be a ChapterExecution.")

        chapter_id = execution.chapter.chapter_id
        path = self._snapshot_path(chapter_id)

        data = self._serialize_execution(execution)
        temporary_path = path.with_suffix(".tmp")

        try:
            temporary_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return path

    def load(self, chapter_id: str) -> Any:
        """Restore a complete chapter execution from its snapshot."""

        from agents.approval_agent import ApprovalResult
        from agents.research_agent import ResearchResult
        from agents.review_agent import ReviewResult
        from models.schemas import (
            AuditReport,
            ChapterPlan,
            EvidenceChunk,
            SOPChapter,
        )
        from pipeline.sop_pipeline import ChapterExecution
        from rag.retriever import RetrievedEvidence

        path = self._snapshot_path(chapter_id)

        if not path.is_file():
            raise FileNotFoundError(
                f"No saved execution exists for {chapter_id}."
            )

        try:
            data = json.loads(path.read_text(encoding="utf-8"))

            if data.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("Unsupported execution snapshot version.")

            if data.get("chapter_id") != chapter_id:
                raise ValueError("Snapshot chapter ID does not match.")

            plan = ChapterPlan.model_validate(data["plan"])
            chapter = SOPChapter.model_validate(data["chapter"])
            audit_report = AuditReport.model_validate(data["audit_report"])

            research_data = data["research_result"]

            evidence_items = []
            for item in research_data["evidence"]:
                evidence = EvidenceChunk.model_validate(item["evidence"])
                evidence_items.append(
                    RetrievedEvidence(
                        evidence=evidence,
                        distance=float(item["distance"]),
                    )
                )

            research_result = ResearchResult(
                chapter_id=research_data["chapter_id"],
                research_question=research_data["research_question"],
                evidence=evidence_items,
            )

            review_result = ReviewResult(**data["review_result"])

            approval_data = data["approval"]
            approval_result = ApprovalResult(
                report_id=approval_data["report_id"],
                chapter_id=approval_data["chapter_id"],
                approval_status=approval_data["approval_status"],
                reviewer=approval_data["reviewer"],
                comments=approval_data["comments"],
                export_authorized=approval_data["export_authorized"],
                decided_at=datetime.fromisoformat(
                    approval_data["decided_at"]
                ),
            )

            if not all(
                item == chapter_id
                for item in (
                    plan.chapter_id,
                    research_result.chapter_id,
                    chapter.chapter_id,
                    audit_report.chapter_id,
                    approval_result.chapter_id,
                )
            ):
                raise ValueError(
                    "The saved execution contains inconsistent chapter IDs."
                )

            return ChapterExecution(
                plan=plan,
                research_result=research_result,
                chapter=chapter,
                review_result=review_result,
                audit_report=audit_report,
                approval=approval_result,
            )

        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not restore execution for {chapter_id}: {exc}"
            ) from exc

    def list_saved_chapters(self) -> list[str]:
        """Return saved chapter IDs in catalog order."""

        chapter_ids = []

        for path in self.storage_dir.glob("CH-*.json"):
            if re.fullmatch(r"CH-\d{2}", path.stem):
                chapter_ids.append(path.stem)

        return sorted(chapter_ids)

