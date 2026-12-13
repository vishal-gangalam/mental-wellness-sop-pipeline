
import json
import re
from dataclasses import dataclass, field

from agents.research_agent import ResearchResult
from models.schemas import SOPChapter, ChapterPlan
from providers.base import BaseLLMProvider


@dataclass
class ReviewResult:
    chapter_id: str
    summary: str
    ratings: dict[str, int] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    safety_concerns: list[str] = field(default_factory=list)
    human_review_required: bool = True

    @property
    def has_issues(self) -> bool:
        return bool(self.issues or self.safety_concerns)


class ReviewAgent:
    """Reviews generated SOP chapters; never grants clinical or publication approval."""

    REQUIRED_RATINGS = {
        "completeness",
        "clarity",
        "safety",
    }

    def __init__(self, provider: BaseLLMProvider):
        if not isinstance(provider, BaseLLMProvider):
            raise TypeError("provider must implement BaseLLMProvider")
        self.provider = provider

    def review_chapter(
        self,
        plan: ChapterPlan,
        chapter: SOPChapter,
        research_result: ResearchResult,
    ) -> ReviewResult:

        if not isinstance(plan, ChapterPlan):
            raise TypeError("plan must be a ChapterPlan")
        if not isinstance(chapter, SOPChapter):
            raise TypeError("chapter must be an SOPChapter")
        if not isinstance(research_result, ResearchResult):
            raise TypeError("research_result must be a ResearchResult")

        if not (
            plan.chapter_id == chapter.chapter_id
            == research_result.chapter_id
        ):
            raise ValueError("Chapter IDs do not match")

        if not chapter.content.strip():
            raise ValueError("Chapter content cannot be empty")

        evidence_ids = {
    item.evidence.chunk_id for item in research_result.evidence
}

        prompt = self._build_prompt(plan, chapter, research_result)

        response = self.provider.generate(
            prompt=prompt,
            system_prompt=(
                "[TASK:REVIEW] Review the SOP chapter using only the "
                "provided plan and evidence. Return valid JSON only. "
                "Do not make clinical decisions or approve publication."
            ),
            temperature=0.1,
            max_tokens=2000,
        )

        result = self._parse_response(response, chapter.chapter_id)

        # Deterministic checks performed by Python, not the LLM.
        unknown_citations = set(chapter.citation_ids) - evidence_ids
        if unknown_citations:
            result.issues.append(
                "Chapter contains citation IDs not present in retrieved "
                f"evidence: {sorted(unknown_citations)}"
            )

        if not chapter.citation_ids:
            result.issues.append(
                "Chapter has no evidence citation IDs."
            )

        # Human review is mandatory regardless of the model's response.
        result.human_review_required = True

        return result

    def _build_prompt(
        self,
        plan: ChapterPlan,
        chapter: SOPChapter,
        research_result: ResearchResult,
    ) -> str:

        evidence_text = "\n\n".join(
    (
        f"Evidence ID: {item.evidence.chunk_id}\n"
        f"Document: {item.evidence.document_title}\n"
        f"Category: {item.evidence.category.value}\n"
        f"Content: {item.evidence.content}"
    )
    for item in research_result.evidence
) or "No evidence was retrieved."

        return f"""
Review this synthetic SOP chapter.

CHAPTER PLAN
ID: {plan.chapter_id}
Title: {plan.title}
Objective: {plan.objective}
Required contents: {json.dumps(plan.key_contents)}

GENERATED CHAPTER
ID: {chapter.chapter_id}
Title: {chapter.title}
Content:
{chapter.content}

Citation IDs used:
{json.dumps(chapter.citation_ids)}

RETRIEVED EVIDENCE
{evidence_text}

Assess:
1. Completeness against the chapter plan.
2. Clarity and internal consistency.
3. Safety: flag unsupported or potentially harmful instructions.
4. Whether claims appear supported by the supplied evidence.
5. Whether citations need attention.

Return JSON with exactly these fields:
{{
  "summary": "Short review summary",
  "ratings": {{
    "completeness": 0,
    "clarity": 0,
    "safety": 0
  }},
  "issues": [],
  "recommendations": [],
  "safety_concerns": []
}}

Each rating must be an integer from 0 to 4.
Do not invent evidence, laws, policies, or citations.
Do not diagnose, prescribe treatment, or make clinical decisions.
Do not claim that this chapter is clinically safe or approved.
A qualified human must review the result.
""".strip()

    def _parse_response(
        self,
        response: str,
        chapter_id: str,
    ) -> ReviewResult:

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Provider returned an empty review response")

        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not match:
            raise ValueError("Review response does not contain JSON")

        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError("Review response contains invalid JSON") from exc

        if not isinstance(data, dict):
            raise ValueError("Review response must be a JSON object")

        required_fields = {
            "summary",
            "ratings",
            "issues",
            "recommendations",
            "safety_concerns",
        }

        if set(data.keys()) != required_fields:
            raise ValueError(
                "Review response must contain exactly: "
                f"{sorted(required_fields)}"
            )

        if not isinstance(data["summary"], str) or not data["summary"].strip():
            raise ValueError("Review summary must be a non-empty string")

        ratings = data["ratings"]
        if not isinstance(ratings, dict):
            raise ValueError("Ratings must be a JSON object")

        if set(ratings.keys()) != self.REQUIRED_RATINGS:
            raise ValueError(
                f"Ratings must contain: {sorted(self.REQUIRED_RATINGS)}"
            )

        for name, rating in ratings.items():
            if type(rating) is not int or not 0 <= rating <= 4:
                raise ValueError(
                    f"Rating '{name}' must be an integer from 0 to 4"
                )

        for field_name in (
            "issues",
            "recommendations",
            "safety_concerns",
        ):
            values = data[field_name]
            if not isinstance(values, list) or not all(
                isinstance(value, str) and value.strip()
                for value in values
            ):
                raise ValueError(
                    f"'{field_name}' must be a list of non-empty strings"
                )

        return ReviewResult(
            chapter_id=chapter_id,
            summary=data["summary"].strip(),
            ratings=ratings,
            issues=data["issues"],
            recommendations=data["recommendations"],
            safety_concerns=data["safety_concerns"],
            human_review_required=True,
        )
