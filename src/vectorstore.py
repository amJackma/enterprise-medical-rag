import faiss
import numpy as np
import os
import pickle
from typing import List, Tuple


class VectorStore:
    def __init__(self, dimension: int, use_hnsw: bool = True):
        self.dimension = dimension
        self.text_chunks: List[str] = []

        if use_hnsw:
            # HNSW index for fast approximate search
            self.index = faiss.IndexHNSWFlat(dimension, 32)
            self.index.hnsw.efConstruction = 40
            self.index.hnsw.efSearch = 32
        else:
            # Exact cosine similarity search (requires normalized embeddings)
            self.index = faiss.IndexFlatIP(dimension)

    # -----------------------------------
    # Add embeddings
    # -----------------------------------
    def add_embeddings(self, embeddings: np.ndarray, texts: List[str]):
        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.text_chunks.extend(texts)

    # -----------------------------------
    # Search (returns text + similarity score)
    # -----------------------------------
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:

        if len(self.text_chunks) == 0:
            return []

        query_embedding = np.array([query_embedding]).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results: List[Tuple[str, float]] = []

        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.text_chunks):
                results.append((self.text_chunks[idx], float(score)))

        return results

    # -----------------------------------
    # Save index
    # -----------------------------------
    def save(self, index_path: str, metadata_path: str):
        faiss.write_index(self.index, index_path)

        with open(metadata_path, "wb") as f:
            pickle.dump(self.text_chunks, f)

    # -----------------------------------
    # Load index
    # -----------------------------------
    def load(self, index_path: str, metadata_path: str):
        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError("Index or metadata file not found.")

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as f:
            self.text_chunks = pickle.load(f)
