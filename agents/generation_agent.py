
import json
import re

from pydantic import ValidationError

from agents.research_agent import ResearchResult
from models.schemas import ChapterPlan, SOPChapter
from providers.base import BaseLLMProvider


class GenerationAgent:
    """
    Generates structured SOP chapter drafts using a chapter plan
    and retrieved evidence.
    """

    def __init__(self, provider: BaseLLMProvider):
        self.provider = provider

    def generate_chapter(
        self,
        plan: ChapterPlan,
        research_result: ResearchResult,
    ) -> SOPChapter:

        if not isinstance(plan, ChapterPlan):
            raise TypeError("A valid ChapterPlan is required.")

        if not isinstance(research_result, ResearchResult):
            raise TypeError("A valid ResearchResult is required.")

        if plan.chapter_id != research_result.chapter_id:
            raise ValueError(
                "Plan and research chapter IDs do not match."
            )

        # Fail closed when no supporting evidence is available.
        if not research_result.evidence:
            raise ValueError(
                "Chapter generation blocked: no research evidence "
                "was retrieved. Resolve the evidence gap first."
            )

        evidence_context = self._format_evidence(research_result)

        prompt = f"""
Generate one draft chapter for an institutional SOP.

CHAPTER:
{plan.chapter_id} : {plan.title}

OBJECTIVE:
{plan.objective}

KEY CONTENTS:
{json.dumps(plan.key_contents, indent=2)}

DEPENDENCIES:
{json.dumps(plan.dependencies)}

SEQUENCE:
{plan.sequence}

RETRIEVED EVIDENCE:
{evidence_context}

GENERATION RULES:

1. Follow the chapter plan.
2. Use retrieved evidence to support factual and procedural claims.
3. Do not invent laws, regulations, URLs, source details or procedures.
4. Cite supporting evidence using its exact Evidence ID.
5. Never create a citation ID that was not supplied.
6. Clearly identify information that needs institutional verification.
7. Use fictional examples only.
8. Never include real student or patient information.
9. Do not diagnose mental health conditions.
10. Do not prescribe treatment.
11. Do not independently make clinical decisions.
12. Human professionals retain responsibility for crisis assessment
    and response decisions.
13. This is a draft, not an approved institutional policy.

Return valid JSON with these fields:

{{
    "chapter_id": "{plan.chapter_id}",
    "title": "{plan.title}",
    "objective": "{plan.objective}",
    "content": "Complete chapter draft in Markdown format.",
    "key_contents": {json.dumps(plan.key_contents)},
    "dependencies": {json.dumps(plan.dependencies)},
    "sequence": {plan.sequence},
    "citation_ids": ["EXACT_EVIDENCE_ID"]
}}

Return only the JSON object.
"""

        response = self.provider.generate(
            prompt=prompt,
            system_prompt=(
                "[TASK:GENERATE] You are an SOP generation agent. "
                "Generate a structured, evidence-grounded draft. "
                "Return valid JSON only."
            ),
            temperature=0.2,
            max_tokens=3000,
        )

        chapter_data = self._parse_response(response)

        # Python owns chapter identity and configuration.
        chapter_data["chapter_id"] = plan.chapter_id
        chapter_data["title"] = plan.title
        chapter_data["objective"] = plan.objective
        chapter_data["key_contents"] = plan.key_contents
        chapter_data["dependencies"] = plan.dependencies
        chapter_data["sequence"] = plan.sequence

        # Validate that citations reference retrieved evidence.
        valid_evidence_ids = {
            item.evidence.chunk_id
            for item in research_result.evidence
        }

        citation_ids = chapter_data.get("citation_ids", [])

        if not isinstance(citation_ids, list):
            raise ValueError("Citation IDs must be a list.")

        unknown_citations = set(citation_ids) - valid_evidence_ids

        if unknown_citations:
            raise ValueError(
                f"Unsupported citation IDs detected: "
                f"{sorted(unknown_citations)}"
            )

        try:
            return SOPChapter.model_validate(chapter_data)

        except ValidationError as error:
            raise ValueError(
                f"Generated chapter failed validation: {error}"
            ) from error

    @staticmethod
    def _format_evidence(research_result: ResearchResult) -> str:

        formatted = []

        for item in research_result.evidence:
            evidence = item.evidence

            formatted.append(
                f"""
Evidence ID: {evidence.chunk_id}
Document: {evidence.document_title}
Page: {evidence.page_number}
Category: {evidence.category.value}

Evidence content:
{evidence.content}
"""
            )

        return "\n".join(formatted)

    @staticmethod
    def _parse_response(response: str) -> dict:

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Provider returned an empty response.")

        cleaned = response.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1 or end < start:
            raise ValueError("Provider response contains no JSON object.")

        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as error:
            raise ValueError("Provider returned invalid JSON.") from error

        if not isinstance(data, dict):
            raise ValueError("Generation response must be a JSON object.")

        data.pop("provider", None)
        data.pop("is_mock", None)

        return data
