from typing import List, Tuple
import numpy as np


class Retriever:
    def __init__(
        self,
        embedding_model,
        vector_store,
        top_k: int = 3,
        use_mmr: bool = True,
        lambda_param: float = 0.5,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.use_mmr = use_mmr
        self.lambda_param = lambda_param

    # -----------------------------------
    # Max Marginal Relevance (MMR)
    # -----------------------------------
    def _mmr(
        self,
        query_embedding: np.ndarray,
        candidates: List[Tuple[str, float]],
        k: int,
    ) -> List[str]:

        if not candidates:
            return []

        candidate_texts = [c[0] for c in candidates]
        similarity_to_query = np.array([c[1] for c in candidates])

        # Precompute embeddings for diversity calculation
        candidate_embeddings = self.embedding_model.embed_texts(candidate_texts)

        selected_indices = []

        while len(selected_indices) < min(k, len(candidates)):
            if not selected_indices:
                idx = int(np.argmax(similarity_to_query))
                selected_indices.append(idx)
            else:
                remaining = list(set(range(len(candidates))) - set(selected_indices))

                mmr_scores = []

                for i in remaining:
                    diversity = max(
                        np.dot(candidate_embeddings[i], candidate_embeddings[j])
                        for j in selected_indices
                    )

                    score = (
                        self.lambda_param * similarity_to_query[i]
                        - (1 - self.lambda_param) * diversity
                    )

                    mmr_scores.append((i, score))

                idx = max(mmr_scores, key=lambda x: x[1])[0]
                selected_indices.append(idx)

        return [candidate_texts[i] for i in selected_indices]

    # -----------------------------------
    # Public Retrieval Method
    # -----------------------------------
    def retrieve(self, query: str) -> List[str]:
        """
        Retrieve top_k relevant chunks using:
        - Vector similarity
        - Optional MMR for diversity
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # Embed query (cached internally)
        query_embedding = self.embedding_model.embed_query(query)

        # Retrieve more candidates than top_k for MMR
        raw_results = self.vector_store.search(
            query_embedding,
            top_k=self.top_k * 2 if self.use_mmr else self.top_k
        )

        if not raw_results:
            return []

        if self.use_mmr:
            return self._mmr(query_embedding, raw_results, self.top_k)
        else:
            # Standard top_k by similarity
            return [r[0] for r in raw_results[:self.top_k]]
