
from dataclasses import dataclass, field

from models.schemas import EvidenceChunk


@dataclass
class CitationFinding:
    code: str
    message: str


@dataclass
class CitationValidationResult:
    valid: bool
    findings: list[CitationFinding] = field(default_factory=list)

    @property
    def finding_count(self) -> int:
        return len(self.findings)


class CitationValidator:
    """
    Validates chapter citation IDs against retrieved evidence.

    This validator checks citation traceability. It does not establish
    whether a source is factually correct or authoritative.
    """

    def validate(
        self,
        citation_ids: list[str],
        evidence_chunks: list[EvidenceChunk],
        require_citations: bool = True,
    ) -> CitationValidationResult:

        findings = []

        if not isinstance(citation_ids, list):
            return CitationValidationResult(
                valid=False,
                findings=[
                    CitationFinding(
                        code="INVALID_CITATION_FORMAT",
                        message="Citation IDs must be provided as a list.",
                    )
                ],
            )

        if require_citations and not citation_ids:
            findings.append(
                CitationFinding(
                    code="MISSING_CITATIONS",
                    message="The chapter does not contain any citations.",
                )
            )

        available_ids = {
            evidence.chunk_id
            for evidence in evidence_chunks
        }

        for citation_id in citation_ids:
            if not isinstance(citation_id, str) or not citation_id.strip():
                findings.append(
                    CitationFinding(
                        code="INVALID_CITATION_ID",
                        message="An empty or invalid citation ID was provided.",
                    )
                )
                continue

            if citation_id not in available_ids:
                findings.append(
                    CitationFinding(
                        code="UNKNOWN_CITATION",
                        message=(
                            f"Citation '{citation_id}' does not match "
                            "any retrieved evidence chunk."
                        ),
                    )
                )

        return CitationValidationResult(
            valid=len(findings) == 0,
            findings=findings,
        )
