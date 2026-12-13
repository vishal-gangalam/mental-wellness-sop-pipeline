
import json
import os
from dataclasses import dataclass
from pathlib import Path

from agents.approval_agent import (
    ApprovalResult,
    HumanApprovalAgent,
)
from models.schemas import SOPChapter


@dataclass
class ExportResult:
    markdown_path: str
    json_path: str
    chapter_count: int


class SOPExporter:
    """Exports an SOP only after every chapter receives human approval."""

    def __init__(self):
        self.approval_agent = HumanApprovalAgent()

    def export(
        self,
        chapters: list[SOPChapter],
        approvals: list[ApprovalResult],
        output_dir: str | Path,
        filename: str = "mental_wellness_sop",
    ) -> ExportResult:

        self._validate_inputs(chapters, approvals, filename)

        approval_by_chapter = {
            approval.chapter_id: approval for approval in approvals
        }

        # Enforce human approval for every chapter.
        for chapter in chapters:
            approval = approval_by_chapter.get(chapter.chapter_id)

            if approval is None:
                raise PermissionError(
                    f"No approval record for {chapter.chapter_id}"
                )

            if not self.approval_agent.authorize_export(approval):
                raise PermissionError(
                    f"Export blocked: {chapter.chapter_id} "
                    "does not have valid human approval."
                )

        ordered_chapters = sorted(
            chapters,
            key=lambda chapter: chapter.sequence,
        )

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        markdown_path = output_path / f"{filename}.md"
        json_path = output_path / f"{filename}.json"

        markdown_content = self._build_markdown(ordered_chapters)

        structured_data = {
            "document_title": "Engineering College Mental Wellness "
                              "Crisis Response SOP",
            "document_status": "HUMAN_APPROVED",
            "chapter_count": len(ordered_chapters),
            "chapters": [
                chapter.model_dump(mode="json")
                for chapter in ordered_chapters
            ],
            "approvals": [
                {
                    "report_id": approval_by_chapter[
                        chapter.chapter_id
                    ].report_id,
                    "chapter_id": chapter.chapter_id,
                    "approval_status": approval_by_chapter[
                        chapter.chapter_id
                    ].approval_status,
                    "reviewer": approval_by_chapter[
                        chapter.chapter_id
                    ].reviewer,
                    "comments": approval_by_chapter[
                        chapter.chapter_id
                    ].comments,
                    "decided_at": approval_by_chapter[
                        chapter.chapter_id
                    ].decided_at.isoformat(),
                }
                for chapter in ordered_chapters
            ],
        }

        json_content = json.dumps(
            structured_data,
            indent=2,
            ensure_ascii=False,
        )

        # Write temporary files first so incomplete writes do not
        # replace existing final exports.
        markdown_temp = markdown_path.with_suffix(".md.tmp")
        json_temp = json_path.with_suffix(".json.tmp")

        try:
            markdown_temp.write_text(
                markdown_content,
                encoding="utf-8",
            )
            json_temp.write_text(
                json_content,
                encoding="utf-8",
            )

            os.replace(markdown_temp, markdown_path)
            os.replace(json_temp, json_path)

        finally:
            if markdown_temp.exists():
                markdown_temp.unlink()

            if json_temp.exists():
                json_temp.unlink()

        return ExportResult(
            markdown_path=str(markdown_path.resolve()),
            json_path=str(json_path.resolve()),
            chapter_count=len(ordered_chapters),
        )

    @staticmethod
    def _validate_inputs(chapters, approvals, filename):

        if not isinstance(chapters, list) or not chapters:
            raise ValueError("At least one SOP chapter is required.")

        if not all(
            isinstance(chapter, SOPChapter)
            for chapter in chapters
        ):
            raise TypeError("All chapters must be SOPChapter objects.")

        if not isinstance(approvals, list):
            raise TypeError("approvals must be a list.")

        if not all(
            isinstance(approval, ApprovalResult)
            for approval in approvals
        ):
            raise TypeError(
                "All approvals must be ApprovalResult objects."
            )

        chapter_ids = [chapter.chapter_id for chapter in chapters]

        if len(chapter_ids) != len(set(chapter_ids)):
            raise ValueError("Duplicate chapter IDs are not allowed.")

        approval_ids = [approval.chapter_id for approval in approvals]

        if len(approval_ids) != len(set(approval_ids)):
            raise ValueError("Duplicate approval records are not allowed.")

        if set(chapter_ids) != set(approval_ids):
            raise ValueError(
                "Approval records must match the supplied chapters exactly."
            )

        if (
            not isinstance(filename, str)
            or not filename.strip()
            or Path(filename).name != filename
            or filename in {".", ".."}
        ):
            raise ValueError("filename must be a simple non-empty name.")

    @staticmethod
    def _build_markdown(chapters):

        lines = [
            "# Engineering College Mental Wellness "
            "Crisis Response SOP",
            "",
            "> Status: Human-approved export.",
            "",
            "This document is a generated institutional draft. "
            "Its use must remain consistent with the institution's "
            "approved policies and applicable requirements.",
            "",
            "---",
            "",
        ]

        for chapter in chapters:
            lines.extend([
                f"## {chapter.chapter_id}: {chapter.title}",
                "",
                f"**Objective:** {chapter.objective}",
                "",
                "### Key Contents",
                "",
            ])

            for item in chapter.key_contents:
                lines.append(f"- {item}")

            lines.extend([
                "",
                "### Chapter Content",
                "",
                chapter.content,
                "",
                "### Dependencies",
                "",
            ])

            if chapter.dependencies:
                for dependency in chapter.dependencies:
                    lines.append(f"- {dependency}")
            else:
                lines.append("- None")

            lines.extend([
                "",
                "### Evidence Citation IDs",
                "",
            ])

            if chapter.citation_ids:
                for citation_id in chapter.citation_ids:
                    lines.append(f"- `{citation_id}`")
            else:
                lines.append("- None")

            lines.extend(["", "---", ""])

        return "\n".join(lines)
