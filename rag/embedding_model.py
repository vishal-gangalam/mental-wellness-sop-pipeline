
from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL


class EmbeddingModel:
    """
    Converts text into normalized numerical embeddings.
    The model is loaded only when embeddings are requested.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL, model=None):
        if not model_name or not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")

        self.model_name = model_name
        self._model = model

    def _load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list):
            raise TypeError("Input must be a list of strings.")

        if not texts:
            return []

        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every input item must be a string.")

            if not text.strip():
                raise ValueError("Input texts cannot contain empty strings.")

        model = self._load_model()

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return [
            [float(value) for value in embedding]
            for embedding in embeddings
        ]

    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        embeddings = self.embed_texts([query])

        return embeddings[0]
