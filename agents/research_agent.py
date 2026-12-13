
from dataclasses import dataclass, field

from models.enums import DocumentCategory
from rag.retriever import EvidenceRetriever, RetrievedEvidence


@dataclass
class ResearchResult:
    chapter_id: str
    research_question: str
    evidence: list[RetrievedEvidence] = field(default_factory=list)

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)


class ResearchAgent:
    """
    Retrieves source evidence relevant to an SOP chapter.

    This agent does not diagnose students, prescribe treatment,
    or make clinical decisions.
    """

    def __init__(
        self,
        retriever: EvidenceRetriever,
        top_k: int = 5,
    ):
        if retriever is None:
            raise ValueError("An evidence retriever is required.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.retriever = retriever
        self.top_k = top_k

    def research(
        self,
        chapter_id: str,
        research_question: str,
        category: DocumentCategory | None = None,
    ) -> ResearchResult:

        if not isinstance(chapter_id, str):
            raise TypeError("Chapter ID must be a string.")

        if not chapter_id.strip():
            raise ValueError("Chapter ID cannot be empty.")

        if not isinstance(research_question, str):
            raise TypeError("Research question must be a string.")

        if not research_question.strip():
            raise ValueError("Research question cannot be empty.")

        if category is not None and not isinstance(
            category, DocumentCategory
        ):
            raise TypeError("category must be a DocumentCategory.")

        evidence = self.retriever.search(
            query=research_question,
            top_k=self.top_k,
            category=category,
        )

        return ResearchResult(
            chapter_id=chapter_id,
            research_question=research_question,
            evidence=evidence,
        )
