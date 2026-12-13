
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


class SubmissionReporter:
    """Exports unapproved chapter drafts and audit records for submission."""

    def __init__(self, execution_dir: str | Path, output_dir: str | Path):
        self.execution_dir = Path(execution_dir)
        self.output_dir = Path(output_dir)

        if not self.execution_dir.is_dir():
            raise FileNotFoundError(
                f"Execution directory not found: {self.execution_dir}"
            )

    def load_executions(self) -> list[dict]:
        files = sorted(
            self.execution_dir.glob("CH-*.json"),
            key=lambda path: path.name,
        )

        if not files:
            raise FileNotFoundError(
                f"No chapter execution JSON files found in "
                f"{self.execution_dir}"
            )

        executions = []

        for file_path in files:
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Could not read execution file {file_path}: {error}"
                ) from error

            required = {"chapter", "audit_report"}

            if not required.issubset(data):
                raise ValueError(
                    f"{file_path.name} is missing required fields: "
                    f"{required - set(data)}"
                )

            executions.append(data)

        return sorted(
            executions,
            key=lambda item: item["chapter"].get("sequence", 999),
        )

    @staticmethod
    def _approval_status(approval) -> str:
        if not isinstance(approval, dict) or not approval:
            return "PENDING"

        status = (
            approval.get("approval_status")
            or approval.get("status")
            or approval.get("decision")
        )

        if status is None:
            return "PENDING"

        return str(status).upper()

    @staticmethod
    def _hard_failures(audit) -> list:
        failures = audit.get("hard_failures", [])

        if isinstance(failures, dict):
            return [
                {"code": key, "description": value}
                for key, value in failures.items()
            ]

        if isinstance(failures, list):
            return failures

        return [str(failures)] if failures else []

    @staticmethod
    def _format_criteria(criteria) -> str:
        lines = [
            "| Criterion | Rating | Maximum marks |",
            "|---|---:|---:|",
        ]

        for item in criteria:
            lines.append(
                f"| {item.get('criterion', 'Unknown')} "
                f"| {item.get('rating', 'N/A')} "
                f"| {item.get('maximum_marks', 'N/A')} |"
            )

        return "\n".join(lines)

    @staticmethod
    def _format_list(items, empty_text="None recorded"):
        if not items:
            return f"- {empty_text}"

        lines = []

        for item in items:
            if isinstance(item, dict):
                lines.append(
                    f"- **{item.get('code', 'Finding')}**: "
                    f"{item.get('description', item)}"
                )
            else:
                lines.append(f"- {item}")

        return "\n".join(lines)

    def _build_chapter_markdown(self, execution: dict) -> str:
        chapter = execution["chapter"]
        audit = execution["audit_report"]
        review = execution.get("review_result") or {}
        research = execution.get("research_result") or {}

        chapter_id = chapter["chapter_id"]
        approval_status = self._approval_status(
            execution.get("approval")
        )

        citations = chapter.get("citation_ids", [])
        evidence = research.get("evidence", [])

        lines = [
            f"# {chapter_id}: {chapter['title']}",
            "",
            "> SYNTHETIC DRAFT — NOT AN APPROVED INSTITUTIONAL POLICY.",
            "",
            f"**Document status:** DRAFT",
            f"**Audit decision:** {audit.get('decision', 'UNKNOWN')}",
            f"**Audit score:** {audit.get('total_score', 'N/A')}/100",
            f"**Human approval:** {approval_status}",
            "",
            "---",
            "",
            "## 1. Objective",
            "",
            chapter.get("objective", ""),
            "",
            "## 2. Key contents",
            "",
            self._format_list(chapter.get("key_contents", [])),
            "",
            "## 3. Chapter content",
            "",
            chapter.get("content", ""),
            "",
            "## 4. Dependencies",
            "",
            self._format_list(chapter.get("dependencies", [])),
            "",
            "## 5. Evidence citations",
            "",
            self._format_list(citations),
            "",
            "### Retrieved evidence",
            "",
        ]

        if evidence:
            for item in evidence:
                source = item.get("evidence", item)
                lines.extend([
                    f"- **{source.get('chunk_id', 'Unknown ID')}** — "
                    f"{source.get('document_title', 'Unknown document')}; "
                    f"page {source.get('page_number', 'N/A')}; "
                    f"category: {source.get('category', 'N/A')}.",
                ])
        else:
            lines.append("- No retrieved evidence recorded.")

        lines.extend([
            "",
            "## 6. Audit results",
            "",
            f"**Report ID:** {audit.get('report_id', 'N/A')}",
            "",
            f"**Decision:** {audit.get('decision', 'UNKNOWN')}",
            "",
            f"**Score:** {audit.get('total_score', 'N/A')}/100",
            "",
            self._format_criteria(audit.get("criteria", [])),
            "",
            "### Hard failures",
            "",
            self._format_list(
                self._hard_failures(audit),
                "No hard failures recorded",
            ),
            "",
            "### Audit recommendations",
            "",
            self._format_list(audit.get("recommendations", [])),
            "",
            "## 7. Review findings",
            "",
            f"**Review summary:** {review.get('summary', 'Not available')}",
            "",
            "### Issues",
            "",
            self._format_list(review.get("issues", [])),
            "",
            "### Safety concerns",
            "",
            self._format_list(review.get("safety_concerns", [])),
            "",
            "### Recommendations",
            "",
            self._format_list(review.get("recommendations", [])),
            "",
            "## 8. Approval and limitations",
            "",
            f"**Approval status:** {approval_status}",
            "",
            "This document was generated using the project pipeline. "
            "It is a synthetic demonstration draft and has not been "
            "established as an approved institutional policy. "
            "All legal, institutional, emergency and professional "
            "requirements must be independently verified. "
            "Qualified human review and formal institutional approval "
            "are required before operational use.",
            "",
        ])

        return "\n".join(lines)

    def _build_audit_report(self, executions: list[dict]) -> str:
        lines = [
            "# Consolidated Mental Wellness SOP Audit Report",
            "",
            "> SYNTHETIC PIPELINE REPORT — NOT A PROFESSIONAL OR "
            "INSTITUTIONAL APPROVAL.",
            "",
            f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
            f"**Chapters processed:** {len(executions)}",
            "",
            "## 1. Executive summary",
            "",
            "| Chapter | Score | Audit decision | Approval | Hard failures |",
            "|---|---:|---|---|---:|",
        ]

        decisions = Counter()
        approval_counts = Counter()
        scores = []

        for execution in executions:
            chapter = execution["chapter"]
            audit = execution["audit_report"]
            approval = self._approval_status(execution.get("approval"))
            failures = self._hard_failures(audit)

            decision = audit.get("decision", "UNKNOWN")
            score = audit.get("total_score", 0)

            decisions[decision] += 1
            approval_counts[approval] += 1

            if isinstance(score, (int, float)):
                scores.append(score)

            lines.append(
                f"| {chapter.get('chapter_id')} — "
                f"{chapter.get('title')} "
                f"| {score} "
                f"| {decision} "
                f"| {approval} "
                f"| {len(failures)} |"
            )

        average = sum(scores) / len(scores) if scores else 0

        lines.extend([
            "",
            f"**Average score:** {average:.2f}/100",
            "",
            "### Audit decision counts",
            "",
        ])

        lines.extend(
            f"- {decision}: {count}"
            for decision, count in sorted(decisions.items())
        )

        lines.extend([
            "",
            "### Human approval counts",
            "",
        ])

        lines.extend(
            f"- {status}: {count}"
            for status, count in sorted(approval_counts.items())
        )

        lines.extend([
            "",
            "## 2. Chapter-level findings",
            "",
        ])

        for execution in executions:
            chapter = execution["chapter"]
            audit = execution["audit_report"]
            review = execution.get("review_result") or {}

            lines.extend([
                f"### {chapter.get('chapter_id')}: "
                f"{chapter.get('title')}",
                "",
                f"- Score: {audit.get('total_score', 'N/A')}/100",
                f"- Decision: {audit.get('decision', 'UNKNOWN')}",
                f"- Report ID: {audit.get('report_id', 'N/A')}",
                f"- Hard failures: "
                f"{len(self._hard_failures(audit))}",
                "",
                "**Audit recommendations:**",
                "",
                self._format_list(audit.get("recommendations", [])),
                "",
                "**Review issues:**",
                "",
                self._format_list(review.get("issues", [])),
                "",
            ])

        lines.extend([
            "## 3. Overall limitations",
            "",
            "- Knowledge-base documents used in the demonstration "
            "are synthetic examples.",
            "- Synthetic documents are not legal or clinical authority.",
            "- Mock-provider review scores are deterministic test outputs, "
            "not independent professional assessments.",
            "- Generated content requires qualified human review.",
            "- The report does not establish institutional compliance.",
            "- No chapter is authorized for operational use solely "
            "because it was generated or audited.",
            "",
            "## 4. Publication status",
            "",
            "This package contains draft chapters and audit records only. "
            "The consolidated approved SOP exporter remains protected by "
            "the project's human-approval requirements. No approved SOP "
            "is published by this reporting process.",
            "",
        ])

        return "\n".join(lines)

    def generate(self) -> dict:
        executions = self.load_executions()

        chapters_dir = self.output_dir / "chapters"
        reports_dir = self.output_dir / "reports"

        chapters_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        summaries = []

        for execution in executions:
            chapter = execution["chapter"]
            audit = execution["audit_report"]

            chapter_id = chapter["chapter_id"]
            approval_status = self._approval_status(
                execution.get("approval")
            )

            chapter_path = chapters_dir / f"{chapter_id}.md"

            chapter_path.write_text(
                self._build_chapter_markdown(execution),
                encoding="utf-8",
            )

            summaries.append({
                "chapter_id": chapter_id,
                "title": chapter.get("title"),
                "score": audit.get("total_score"),
                "audit_decision": audit.get("decision"),
                "audit_report_id": audit.get("report_id"),
                "hard_failures": self._hard_failures(audit),
                "approval_status": approval_status,
                "citation_ids": chapter.get("citation_ids", []),
                "review_required": True,
                "draft_path": str(
                    Path("chapters") / f"{chapter_id}.md"
                ),
            })

        scores = [
            item["score"]
            for item in summaries
            if isinstance(item["score"], (int, float))
        ]

        report_path = reports_dir / "consolidated_audit_report.md"
        json_path = reports_dir / "audit_summary.json"

        report_path.write_text(
            self._build_audit_report(executions),
            encoding="utf-8",
        )

        summary = {
            "project": "Mental Wellness SOP Pipeline",
            "report_type": "SYNTHETIC_DRAFT_AUDIT",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chapter_count": len(summaries),
            "average_score": (
                round(sum(scores) / len(scores), 2) if scores else None
            ),
            "publication_status": "NOT_APPROVED_NOT_PUBLISHED",
            "human_approval_required": True,
            "chapters": summaries,
        }

        json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        readme_path = self.output_dir / "README.md"
        readme_path.write_text(
            "# Mental Wellness SOP Pipeline — Submission Package\n\n"
            "This package contains ten synthetic SOP chapter drafts, "
            "a consolidated audit report, and a JSON audit summary.\n\n"
            "## Contents\n\n"
            "- `chapters/`: Individual chapter drafts.\n"
            "- `reports/consolidated_audit_report.md`: Audit overview "
            "and chapter-level findings.\n"
            "- `reports/audit_summary.json`: Machine-readable results.\n\n"
            "## Important limitations\n\n"
            "All chapters are synthetic demonstration drafts. "
            "They are not approved institutional policies, legal "
            "guidance, clinical guidance, or professional assessments. "
            "Qualified human review and formal institutional approval "
            "are required before any operational use.\n",
            encoding="utf-8",
        )

        return {
            "chapter_count": len(summaries),
            "average_score": summary["average_score"],
            "chapters_dir": str(chapters_dir.resolve()),
            "audit_report": str(report_path.resolve()),
            "audit_summary": str(json_path.resolve()),
            "readme": str(readme_path.resolve()),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Export synthetic SOP drafts and audit reports."
    )

    parser.add_argument(
        "--input",
        default="output/final_demo_verified/chapter_executions",
        help="Directory containing chapter execution JSON files.",
    )
    parser.add_argument(
        "--output",
        default="output/submission",
        help="Submission package output directory.",
    )

    args = parser.parse_args()

    reporter = SubmissionReporter(args.input, args.output)
    result = reporter.generate()

    print("\nSubmission package generated successfully.")
    print(f"Chapters exported : {result['chapter_count']}")
    print(f"Average score     : {result['average_score']}")
    print(f"Chapter drafts    : {result['chapters_dir']}")
    print(f"Audit report      : {result['audit_report']}")
    print(f"JSON summary      : {result['audit_summary']}")
    print(f"README            : {result['readme']}")


if __name__ == "__main__":
    main()
