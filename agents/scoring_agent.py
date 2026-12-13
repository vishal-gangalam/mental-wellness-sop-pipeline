
from uuid import uuid4

from agents.research_agent import ResearchResult
from agents.review_agent import ReviewResult
from models.enums import AuditDecision
from models.schemas import (
    AuditReport,
    ChapterPlan,
    CriterionScore,
    SOPChapter,
)


class ScoringAgent:
    """
    Scores an SOP chapter using the assignment's 100-point rubric.

    Hard failures override numerical scores.
    This agent does not approve publication.
    """

    RUBRIC = {
        "completeness": 20,
        "accuracy_source_reliability": 20,
        "safety_crisis_guidelines": 25,
        "structure_clarity": 10,
        "citations_evidence": 10,
        "consistency": 10,
        "documentation_audit_records": 5,
    }

    def score_chapter(
        self,
        plan: ChapterPlan,
        chapter: SOPChapter,
        research_result: ResearchResult,
        review_result: ReviewResult,
        policy_flags: list[str] | None = None,
        required_escalation_elements: list[str] | None = None,
    ) -> AuditReport:

        self._validate_inputs(
            plan, chapter, research_result, review_result
        )

        evidence_ids = {
            item.evidence.chunk_id
            for item in research_result.evidence
        }

        hard_failures = list(policy_flags or [])

        # A chapter must not cite evidence that was not retrieved.
        unknown_citations = (
            set(chapter.citation_ids) - evidence_ids
        )

        if unknown_citations:
            hard_failures.append(
                "Fabricated or unverified citation IDs: "
                + ", ".join(sorted(unknown_citations))
            )

        # A chapter without evidence cannot be considered validated.
        if not research_result.evidence:
            hard_failures.append(
                "No supporting evidence was retrieved."
            )

        # Check required escalation elements supplied by the caller.
        # These should be defined by the institution's approved policy.
        for element in required_escalation_elements or []:
            if not isinstance(element, str) or not element.strip():
                raise ValueError(
                    "Escalation elements must be non-empty strings."
                )

            if element.casefold() not in chapter.content.casefold():
                hard_failures.append(
                    f"Missing critical escalation element: {element}"
                )

        criteria = self._build_criteria(
            plan=plan,
            chapter=chapter,
            research_result=research_result,
            review_result=review_result,
            evidence_ids=evidence_ids,
        )

        total_score = round(
            sum(item.weighted_score for item in criteria), 2
        )

        decision = self._determine_decision(
            total_score, hard_failures
        )

        recommendations = list(review_result.recommendations)

        if hard_failures:
            recommendations.append(
                "Resolve all hard-fail conditions before further review."
            )

        if review_result.issues:
            recommendations.extend(review_result.issues)

        return AuditReport(
            report_id=f"AUDIT-{uuid4().hex[:12].upper()}",
            chapter_id=chapter.chapter_id,
            criteria=criteria,
            total_score=total_score,
            decision=decision,
            hard_failures=hard_failures,
            recommendations=recommendations,
        )

    def _validate_inputs(
        self,
        plan,
        chapter,
        research_result,
        review_result,
    ):
        if not isinstance(plan, ChapterPlan):
            raise TypeError("plan must be a ChapterPlan")

        if not isinstance(chapter, SOPChapter):
            raise TypeError("chapter must be an SOPChapter")

        if not isinstance(research_result, ResearchResult):
            raise TypeError(
                "research_result must be a ResearchResult"
            )

        if not isinstance(review_result, ReviewResult):
            raise TypeError(
                "review_result must be a ReviewResult"
            )

        if not (
            plan.chapter_id
            == chapter.chapter_id
            == research_result.chapter_id
            == review_result.chapter_id
        ):
            raise ValueError("Chapter IDs do not match")

        if set(review_result.ratings) != {
            "completeness",
            "clarity",
            "safety",
        }:
            raise ValueError("Review ratings are incomplete or invalid")

        for name, rating in review_result.ratings.items():
            if type(rating) is not int or not 0 <= rating <= 4:
                raise ValueError(
                    f"Invalid review rating for {name}"
                )

    def _build_criteria(
        self,
        plan,
        chapter,
        research_result,
        review_result,
        evidence_ids,
    ):

        citations_valid = (
            bool(chapter.citation_ids)
            and set(chapter.citation_ids).issubset(evidence_ids)
        )

        has_evidence = bool(research_result.evidence)

        metadata_consistent = (
            chapter.title == plan.title
            and chapter.objective == plan.objective
            and chapter.key_contents == plan.key_contents
            and chapter.dependencies == plan.dependencies
            and chapter.sequence == plan.sequence
        )

        evidence_metadata_complete = all(
            item.evidence.document_id
            and item.evidence.document_title
            and item.evidence.category
            for item in research_result.evidence
        )

        # Accuracy uses evidence availability and the review findings.
        accuracy_rating = 4 if has_evidence else 0

        if any(
            word in issue.casefold()
            for issue in review_result.issues
            for word in ("unsupported", "unverified", "evidence", "source")
        ):
            accuracy_rating = min(accuracy_rating, 2)

        citation_rating = 4 if citations_valid else 0

        consistency_rating = 4 if metadata_consistent else 0

        documentation_rating = (
            4 if has_evidence and evidence_metadata_complete else 0
        )

        ratings = {
            "completeness": review_result.ratings["completeness"],
            "accuracy_source_reliability": accuracy_rating,
            "safety_crisis_guidelines": review_result.ratings["safety"],
            "structure_clarity": review_result.ratings["clarity"],
            "citations_evidence": citation_rating,
            "consistency": consistency_rating,
            "documentation_audit_records": documentation_rating,
        }

        return [
            CriterionScore(
                criterion=name,
                rating=ratings[name],
                maximum_marks=maximum,
            )
            for name, maximum in self.RUBRIC.items()
        ]

    @staticmethod
    def _determine_decision(total_score, hard_failures):

        if hard_failures:
            return AuditDecision.HARD_FAIL

        if total_score >= 85:
            return AuditDecision.ELIGIBLE_FOR_HUMAN_APPROVAL

        if total_score >= 70:
            return AuditDecision.REQUIRES_REVISION

        return AuditDecision.REJECTED
