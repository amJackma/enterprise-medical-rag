from typing import List
import numpy as np


class Retriever:
    def __init__(self, embedding_model, vector_store, top_k: int = 3):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> List[str]:
        """
        Retrieve top_k relevant chunks for query.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # Get query embedding (cached internally)
        query_embedding = self.embedding_model.embed_query(query)

        # Perform vector search
        results = self.vector_store.search(query_embedding, self.top_k)

        return results
