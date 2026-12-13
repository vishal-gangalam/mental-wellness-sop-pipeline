
"""Initialize the RAG knowledge base and retrieval components."""

from dataclasses import dataclass
from pathlib import Path

from rag.embedding_model import EmbeddingModel
from rag.vector_store import ChromaVectorStore
from rag.knowledge_base_indexer import KnowledgeBaseIndexer
from rag.retriever import EvidenceRetriever


@dataclass
class RAGComponents:
    vector_store: ChromaVectorStore
    indexer: KnowledgeBaseIndexer
    retriever: EvidenceRetriever
    files_processed: int
    chunks_indexed: int


def initialize_rag(
    knowledge_base_dir: str | Path,
    persist_directory: str | Path,
) -> RAGComponents:
    """Initialize, index, and return all RAG components."""

    embedding_model = EmbeddingModel()

    vector_store = ChromaVectorStore(
        persist_directory=persist_directory,
        embedding_model=embedding_model,
    )

    indexer = KnowledgeBaseIndexer(
        vector_store=vector_store,
        knowledge_base_dir=knowledge_base_dir,
    )

    indexing_result = indexer.index_all()

    if indexing_result.database_total == 0:
        raise ValueError("Knowledge base indexing produced no evidence.")

    retriever = EvidenceRetriever(vector_store)

    return RAGComponents(
        vector_store=vector_store,
        indexer=indexer,
        retriever=retriever,
        files_processed=indexing_result.files_processed,
        chunks_indexed=indexing_result.chunks_indexed,
    )
