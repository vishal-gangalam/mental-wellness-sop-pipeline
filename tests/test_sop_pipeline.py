
import pytest

from providers.mock_provider import MockProvider
from pipeline.sop_pipeline import SOPPipeline


class EmptyRetriever:
    """Test retriever that deliberately returns no evidence."""

    def search(self, query, top_k=5, category=None):
        return []


@pytest.fixture
def pipeline():
    return SOPPipeline(
        provider=MockProvider(),
        retriever=EmptyRetriever(),
    )


def test_pipeline_initializes(pipeline):
    assert pipeline is not None
    assert pipeline.executions == {}


def test_pipeline_summary_starts_empty(pipeline):
    result = pipeline.summary()

    assert result["chapters_processed"] == 0
    assert result["chapters"] == []
    assert result["human_approval_required"] is True


def test_pipeline_rejects_missing_provider():
    with pytest.raises(ValueError, match="provider"):
        SOPPipeline(provider=None, retriever=EmptyRetriever())


def test_pipeline_rejects_missing_retriever():
    with pytest.raises(ValueError, match="retriever"):
        SOPPipeline(provider=MockProvider(), retriever=None)


def test_pipeline_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        SOPPipeline(
            provider=MockProvider(),
            retriever=EmptyRetriever(),
            top_k=0,
        )


def test_pipeline_requires_chapter_plan(pipeline):
    with pytest.raises(TypeError, match="ChapterPlan"):
        pipeline.run_chapter("CH-01")


def test_pipeline_fails_closed_when_no_evidence(pipeline):
    from pipeline.chapter_catalog import get_chapter_catalog

    first_chapter = get_chapter_catalog()[0]

    with pytest.raises(ValueError, match="No supporting evidence"):
        pipeline.run_chapter(first_chapter)

    assert pipeline.executions == {}


def test_get_execution_rejects_unknown_chapter(pipeline):
    with pytest.raises(KeyError, match="CH-01"):
        pipeline.get_execution("CH-01")
