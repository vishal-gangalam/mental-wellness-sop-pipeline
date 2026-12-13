
import json
import re

from providers.base import BaseLLMProvider


class MockProvider(BaseLLMProvider):
    """
    Deterministic mock LLM provider.

    Supports planning, SOP chapter generation, and content review.
    All outputs are synthetic. No API key is required.
    """

    def __init__(self):
        self.provider_name = "mock"
        self.is_mock = True

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> str:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

        system_prompt = system_prompt or ""

        if "[TASK:PLAN]" in system_prompt:
            return self._create_plan(prompt)

        if "[TASK:GENERATE]" in system_prompt:
            return self._generate_chapter(prompt)

        if "[TASK:REVIEW]" in system_prompt:
            return self._review_content(prompt)

        return self._default_response(prompt)

    # --------------------------------------------------
    # HELPER: EXTRACT CHAPTER DETAILS
    # --------------------------------------------------

    def _extract_chapter_details(self, prompt: str) -> tuple:
        chapter_match = re.search(r"CH-\d{2}", prompt)

        chapter_id = (
            chapter_match.group(0)
            if chapter_match
            else "CH-01"
        )

        title_match = re.search(
            r"CH-\d{2}\s*:\s*([^\n]+)",
            prompt,
        )

        title = (
            title_match.group(1).strip()
            if title_match
            else "Introduction and Scope"
        )

        return chapter_id, title

    def _extract_evidence_ids(self, prompt: str) -> list[str]:
        """Extract only evidence IDs explicitly present in the prompt."""

        return list(dict.fromkeys(
            re.findall(
                r"Evidence ID:\s*([^\s]+)",
                prompt,
            )
        ))

    # --------------------------------------------------
    # TASK 1: PLANNING
    # --------------------------------------------------

    def _create_plan(self, prompt: str) -> str:
        chapter_id, title = self._extract_chapter_details(prompt)

        plan = {
            "provider": self.provider_name,
            "is_mock": True,
            "chapter_id": chapter_id,
            "title": title,
            "objective": (
                f"Define the fictional institutional requirements "
                f"and scope for {title}."
            ),
            "key_contents": [
                "Purpose and scope",
                "Roles and responsibilities",
                "Applicable institutional procedures",
                "Documentation requirements",
                "Review and approval requirements",
            ],
            "dependencies": [],
            "sequence": int(chapter_id[-2:]),
        }

        return json.dumps(plan, indent=4)

    # --------------------------------------------------
    # TASK 2: SOP GENERATION
    # --------------------------------------------------

    def _generate_chapter(self, prompt: str) -> str:
        chapter_id, title = self._extract_chapter_details(prompt)
        evidence_ids = self._extract_evidence_ids(prompt)

        chapter = {
            "provider": self.provider_name,
            "is_mock": True,
            "chapter_id": chapter_id,
            "title": title,
            "objective": (
                f"Provide a fictional institutional framework "
                f"for {title}."
            ),
            "content": (
                "SYNTHETIC MOCK CONTENT - NOT AN APPROVED POLICY.\n\n"
                "1. Purpose\n"
                "This section describes the fictional institution's "
                "administrative approach to the subject.\n\n"
                "2. Scope\n"
                "These illustrative procedures apply to fictional "
                "institutional roles and scenarios only.\n\n"
                "3. Responsibilities\n"
                "Designated institutional personnel are responsible "
                "for following formally approved procedures and "
                "verified escalation arrangements.\n\n"
                "4. Documentation\n"
                "Illustrative documentation must use synthetic "
                "identifiers and fictional scenarios. Actual student "
                "or patient information must never be entered into "
                "this prototype.\n\n"
                "5. Limitations\n"
                "This generated material is not clinical guidance. "
                "It does not diagnose, prescribe treatment, or make "
                "clinical decisions. Emergency and clinical matters "
                "must be handled by appropriately qualified "
                "professionals under verified institutional procedures."
            ),
            "key_contents": [
                "Purpose",
                "Scope",
                "Responsibilities",
                "Documentation",
                "Limitations",
            ],
            "dependencies": [],
            "sequence": int(chapter_id[-2:]),
            "citation_ids": evidence_ids[:3],
            "status": "COMPLETED",
        }

        return json.dumps(chapter, indent=4)

    # --------------------------------------------------
    # TASK 3: REVIEW
    # --------------------------------------------------

    def _review_content(self, prompt: str) -> str:
        """Return the exact schema expected by ReviewAgent."""

        review = {
            "summary": (
                "Synthetic mock review completed. This is a software "
                "test response, not a professional assessment."
            ),
            "ratings": {
                "completeness": 3,
                "clarity": 3,
                "safety": 2,
            },
            "issues": [
                "Synthetic sources have not been verified as "
                "authoritative legal or institutional guidance."
            ],
            "recommendations": [
                "Verify source authority and applicability.",
                "Validate institutional contacts and procedures.",
                "Obtain qualified human review before operational use.",
            ],
            "safety_concerns": [
                "A mock review cannot establish clinical or "
                "procedural safety."
            ],
        }

        return json.dumps(review, indent=4)

    # --------------------------------------------------
    # DEFAULT RESPONSE
    # --------------------------------------------------

    def _default_response(self, prompt: str) -> str:
        return (
            "[MOCK RESPONSE]\n"
            "This is a deterministic synthetic response.\n"
            f"Input received: {prompt}"
        )
