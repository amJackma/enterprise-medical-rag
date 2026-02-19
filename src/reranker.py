from sentence_transformers import CrossEncoder
from typing import List


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, contexts: List[str], top_k: int = 3) -> List[str]:
        """
        Rerank retrieved contexts using cross-encoder scoring.
        """

        pairs = [[query, context] for context in contexts]
        scores = self.model.predict(pairs)

        scored = list(zip(contexts, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        return [text for text, _ in scored[:top_k]]
