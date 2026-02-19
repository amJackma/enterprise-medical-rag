import numpy as np
from sentence_transformers import SentenceTransformer
from functools import lru_cache


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        normalize: bool = True,
        device: str = "cpu",  # change to "cuda" if GPU available
    ):
        """
        Embedding model wrapper using SentenceTransformers.
        """
        self.model_name = model_name
        self.normalize = normalize
        self.device = device

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.
        Used during indexing.
        """
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            batch_size=128,
            show_progress_bar=False,
        )

        return embeddings

    # -----------------------------
    # Internal cached query embedder
    # -----------------------------
    @lru_cache(maxsize=500)
    def _embed_query_cached(self, query: str) -> tuple:
        """
        Cached embedding computation for query.
        Returns tuple (hashable for caching).
        """
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )

        return tuple(embedding)

    # -----------------------------
    # Public query embedding method
    # -----------------------------
    def embed_query(self, query: str) -> np.ndarray:
        """
        Returns numpy array embedding for query.
        Uses LRU cache internally.
        """
        return np.array(self._embed_query_cached(query))

    # -----------------------------
    # Dimension getter
    # -----------------------------
    def get_dimension(self) -> int:
        """
        Dynamically return embedding vector size.
        """
        return self.model.get_sentence_embedding_dimension()
