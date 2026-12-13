
from enum import Enum


class StageStatus(str, Enum):
    """Status of an individual pipeline stage or chapter."""

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class PipelineStatus(str, Enum):
    """Overall execution status of the application."""

    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class ProviderName(str, Enum):
    """Supported LLM providers."""

    MOCK = "mock"
    GROQ = "groq"


class AuditDecision(str, Enum):
    """Result of the SOP audit."""

    ELIGIBLE_FOR_HUMAN_APPROVAL = "ELIGIBLE_FOR_HUMAN_APPROVAL"
    REQUIRES_REVISION = "REQUIRES_REVISION"
    REJECTED = "REJECTED"
    HARD_FAIL = "HARD_FAIL"


class DocumentCategory(str, Enum):
    """Knowledge base document categories."""

    LEGAL = "legal"
    PUBLIC_HEALTH = "public_health"
    INSTITUTIONAL = "institutional"
    TEMPLATE = "template"
