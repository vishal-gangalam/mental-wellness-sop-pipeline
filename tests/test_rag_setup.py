
from rag.setup import initialize_rag


def test_initialize_rag_with_existing_knowledge_base(
    tmp_path,
    monkeypatch,
):
    from rag.setup import EmbeddingModel

    class FakeEmbeddingModel:
        def embed_texts(self, texts):
            return [[0.1] * 384 for _ in texts]

        def embed_query(self, query):
            return [0.1] * 384

    monkeypatch.setattr(
        "rag.setup.EmbeddingModel",
        lambda: FakeEmbeddingModel(),
    )

    knowledge_base = tmp_path / "knowledge_base"
    knowledge_base.mkdir()

    (knowledge_base / "institutional").mkdir()

    (knowledge_base / "institutional" / "sample.txt").write_text(
        "Synthetic institutional example for testing. "
        "This document is not an approved policy.",
        encoding="utf-8",
    )

    result = initialize_rag(
        knowledge_base_dir=knowledge_base,
        persist_directory=tmp_path / "chroma_db",
    )

    assert result.files_processed == 1
    assert result.chunks_indexed >= 1
    assert result.vector_store.count() >= 1
    assert result.retriever is not None


def test_initialize_rag_rejects_empty_knowledge_base(tmp_path):
    import pytest

    knowledge_base = tmp_path / "empty_kb"
    knowledge_base.mkdir()

    with pytest.raises(ValueError, match="No supported"):
        initialize_rag(
            knowledge_base_dir=knowledge_base,
            persist_directory=tmp_path / "empty_db",
        )
