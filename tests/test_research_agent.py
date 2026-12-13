
import pytest

from agents.research_agent import ResearchAgent
from models.enums import DocumentCategory


class FakeRetriever:
    def __init__(self):
        self.last_call = None

    def search(self, query, top_k=5, category=None):
        self.last_call = {
            "query": query,
            "top_k": top_k,
            "category": category,
        }
        return []


def test_research_agent_initializes():
    retriever = FakeRetriever()

    agent = ResearchAgent(retriever=retriever, top_k=5)

    assert agent.retriever is retriever
    assert agent.top_k == 5


def test_research_agent_rejects_missing_retriever():
    with pytest.raises(ValueError):
        ResearchAgent(retriever=None)


def test_research_agent_rejects_non_integer_top_k():
    with pytest.raises(TypeError):
        ResearchAgent(retriever=FakeRetriever(), top_k="5")


def test_research_agent_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        ResearchAgent(retriever=FakeRetriever(), top_k=0)


def test_research_rejects_non_string_chapter_id():
    agent = ResearchAgent(FakeRetriever())

    with pytest.raises(TypeError):
        agent.research(
            chapter_id=123,
            research_question="How should support procedures be documented?",
        )


def test_research_rejects_empty_chapter_id():
    agent = ResearchAgent(FakeRetriever())

    with pytest.raises(ValueError):
        agent.research(
            chapter_id=" ",
            research_question="How should support procedures be documented?",
        )


def test_research_rejects_non_string_question():
    agent = ResearchAgent(FakeRetriever())

    with pytest.raises(TypeError):
        agent.research(
            chapter_id="CH-01",
            research_question=123,
        )


def test_research_rejects_empty_question():
    agent = ResearchAgent(FakeRetriever())

    with pytest.raises(ValueError):
        agent.research(
            chapter_id="CH-01",
            research_question=" ",
        )


def test_research_rejects_invalid_category():
    agent = ResearchAgent(FakeRetriever())

    with pytest.raises(TypeError):
        agent.research(
            chapter_id="CH-01",
            research_question="Institutional documentation requirements",
            category="legal",
        )


def test_research_returns_result_and_passes_arguments():
    retriever = FakeRetriever()
    agent = ResearchAgent(retriever=retriever, top_k=3)

    result = agent.research(
        chapter_id="CH-01",
        research_question="Institutional documentation requirements",
        category=DocumentCategory.LEGAL,
    )

    assert result.chapter_id == "CH-01"
    assert result.research_question == (
        "Institutional documentation requirements"
    )
    assert result.evidence == []
    assert result.evidence_count == 0

    assert retriever.last_call == {
        "query": "Institutional documentation requirements",
        "top_k": 3,
        "category": DocumentCategory.LEGAL,
    }
