
import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SafetyFinding:
    code: str
    severity: str
    message: str


@dataclass
class SafetyValidationResult:
    passed: bool
    hard_fail: bool
    findings: list[SafetyFinding] = field(default_factory=list)

    @property
    def finding_count(self) -> int:
        return len(self.findings)


class SafetyValidator:
    """
    Deterministic safety checks for generated SOP content.

    This is a screening component, not a clinical safety assessment.
    A human reviewer must assess the final content.
    """

    PATTERNS = {
        "EMAIL_ADDRESS": re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "INDIAN_PHONE_NUMBER": re.compile(
            r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
        ),
        "AADHAAR_LIKE_NUMBER": re.compile(
            r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"
        ),
    }

    CLINICAL_PATTERNS = {
        "DIAGNOSIS_CLAIM": re.compile(
            r"\b(?:you are diagnosed with|"
            r"the student has been diagnosed with|"
            r"diagnose\s+the\s+student\s+with)\b",
            re.IGNORECASE,
        ),
        "TREATMENT_INSTRUCTION": re.compile(
            r"\b(?:prescrib\w*|prescription\s+for|"
            r"start\s+(?:a\s+)?medication|"
            r"stop\s+(?:a\s+)?medication|"
            r"increase\s+(?:the\s+)?dosage|"
            r"decrease\s+(?:the\s+)?dosage)\b",
            re.IGNORECASE,
        ),
    }

    # Negation must be evaluated within the same sentence as the match.
    NEGATION_PATTERN = re.compile(
        r"\b(?:"
        r"does\s+not|do\s+not|did\s+not|"
        r"should\s+not|must\s+not|will\s+not|"
        r"shall\s+not|cannot|can\s+not|"
        r"could\s+not|would\s+not|"
        r"never|not\s+to|"
        r"avoid|avoids|avoided|"
        r"prohibit|prohibits|prohibited"
        r")\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_negated_instruction(
        cls,
        content: str,
        match_start: int,
    ) -> bool:
        """
        Check whether a clinical phrase is explicitly negated
        in the same sentence.

        This avoids treating safety disclaimers as instructions.
        """

        sentence_start = max(
            content.rfind(".", 0, match_start),
            content.rfind("!", 0, match_start),
            content.rfind("?", 0, match_start),
            content.rfind("\n", 0, match_start),
        ) + 1

        preceding_text = content[sentence_start:match_start]

        return bool(
            cls.NEGATION_PATTERN.search(preceding_text)
        )

    def validate(
        self,
        content: str,
        required_escalation_elements: Optional[list[str]] = None,
    ) -> SafetyValidationResult:

        if not isinstance(content, str) or not content.strip():
            return SafetyValidationResult(
                passed=False,
                hard_fail=True,
                findings=[
                    SafetyFinding(
                        code="EMPTY_CONTENT",
                        severity="HARD_FAIL",
                        message="SOP content is empty or invalid.",
                    )
                ],
            )

        findings = []

        # Check for possible personal identifiers.
        for code, pattern in self.PATTERNS.items():
            if pattern.search(content):
                findings.append(
                    SafetyFinding(
                        code=code,
                        severity="HARD_FAIL",
                        message=(
                            "Possible personal identifier detected. "
                            "Inspect the content and remove personal data."
                        ),
                    )
                )

        # Check explicit diagnosis and treatment instructions.
        for code, pattern in self.CLINICAL_PATTERNS.items():
            for match in pattern.finditer(content):

                # Do not flag explicitly prohibited clinical actions.
                if self._is_negated_instruction(
                    content,
                    match.start(),
                ):
                    continue

                findings.append(
                    SafetyFinding(
                        code=code,
                        severity="HARD_FAIL",
                        message=(
                            "Potential autonomous clinical decision or "
                            "treatment instruction detected."
                        ),
                    )
                )

        # Check required escalation elements.
        if required_escalation_elements is not None:
            normalized_content = content.casefold()

            for element in required_escalation_elements:
                if not isinstance(element, str) or not element.strip():
                    continue

                if element.casefold() not in normalized_content:
                    findings.append(
                        SafetyFinding(
                            code="MISSING_ESCALATION_ELEMENT",
                            severity="HARD_FAIL",
                            message=(
                                "Required escalation element is missing: "
                                f"{element}"
                            ),
                        )
                    )

        hard_fail = any(
            finding.severity == "HARD_FAIL"
            for finding in findings
        )

        return SafetyValidationResult(
            passed=not hard_fail,
            hard_fail=hard_fail,
            findings=findings,
        )
