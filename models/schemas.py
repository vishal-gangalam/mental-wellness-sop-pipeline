
from datetime import date, datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from models.enums import (
    StageStatus,
    PipelineStatus,
    ProviderName,
    AuditDecision,
    DocumentCategory,
)


class BaseSchema(BaseModel):
    """Common validation rules for application models."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------
# 1. RETRIEVED EVIDENCE
# --------------------------------------------------

class EvidenceChunk(BaseSchema):
    """A document section retrieved through RAG."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_title: str = Field(min_length=1)

    content: str = Field(min_length=1)

    source_url: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    section_heading: str | None = None

    category: DocumentCategory
    version: str | None = None
    publication_date: date | None = None


# --------------------------------------------------
# 2. CHAPTER PLANNING
# --------------------------------------------------

class ChapterPlan(BaseSchema):
    """Planned structure of an SOP chapter."""

    chapter_id: str = Field(pattern=r"^CH-\d{2}$")

    title: str = Field(min_length=1)
    objective: str = Field(min_length=1)

    key_contents: list[str] = Field(min_length=1)

    dependencies: list[str] = Field(default_factory=list)

    sequence: int = Field(ge=1)


# --------------------------------------------------
# 3. GENERATED SOP CHAPTER
# --------------------------------------------------

class SOPChapter(BaseSchema):
    """Structured output generated for one SOP chapter."""

    chapter_id: str = Field(pattern=r"^CH-\d{2}$")

    title: str = Field(min_length=1)
    objective: str = Field(min_length=1)

    content: str = Field(min_length=1)

    key_contents: list[str] = Field(min_length=1)

    dependencies: list[str] = Field(default_factory=list)

    sequence: int = Field(ge=1)

    # References must point to actual evidence chunk IDs.
    citation_ids: list[str] = Field(default_factory=list)

    status: StageStatus = StageStatus.PENDING


# --------------------------------------------------
# 4. AUDIT CRITERION SCORE
# --------------------------------------------------

class CriterionScore(BaseSchema):
    """Score for one audit criterion."""

    criterion: str = Field(min_length=1)

    rating: int = Field(ge=0, le=4)

    maximum_marks: int = Field(gt=0)

    @property
    def weighted_score(self) -> float:
        """Calculate the weighted score using the project formula."""

        return (self.rating / 4) * self.maximum_marks


# --------------------------------------------------
# 5. COMPLETE AUDIT REPORT
# --------------------------------------------------

class AuditReport(BaseSchema):
    """Results of auditing an SOP."""

    report_id: str = Field(min_length=1)

    chapter_id: str = Field(pattern=r"^CH-\d{2}$")

    criteria: list[CriterionScore] = Field(min_length=1)

    total_score: float = Field(ge=0, le=100)

    decision: AuditDecision

    hard_failures: list[str] = Field(default_factory=list)

    recommendations: list[str] = Field(default_factory=list)

    audited_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# --------------------------------------------------
# 6. PIPELINE CHECKPOINT
# --------------------------------------------------

class PipelineCheckpoint(BaseSchema):
    """Stores enough information to track pipeline execution."""

    current_chapter: str | None = None

    completed_stage: str | None = None

    status: PipelineStatus = PipelineStatus.PARTIAL

    output_path: str | None = None

    input_hash: str = Field(min_length=1)

    configuration_hash: str = Field(min_length=1)

    provider: ProviderName = ProviderName.MOCK

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
