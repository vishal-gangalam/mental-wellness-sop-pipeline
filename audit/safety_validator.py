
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

    # These patterns identify explicit clinical decision language.
    # They are intentionally narrow to reduce false positives.
    CLINICAL_PATTERNS = {
        "DIAGNOSIS_CLAIM": re.compile(
            r"\b(?:you are diagnosed with|the student has been diagnosed with|"
            r"diagnose the student with)\b",
            re.IGNORECASE,
        ),
        "TREATMENT_INSTRUCTION": re.compile(
            r"\b(?:prescribe|prescription for|start medication|"
            r"stop medication|increase the dosage|decrease the dosage)\b",
            re.IGNORECASE,
        ),
    }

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

        # Check for explicit diagnosis or treatment instructions.
        for code, pattern in self.CLINICAL_PATTERNS.items():
            if pattern.search(content):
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

        # Check required escalation elements if a checklist is provided.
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
