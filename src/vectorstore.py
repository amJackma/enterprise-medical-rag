import faiss
import numpy as np
import os
import pickle


class VectorStore:
    def __init__(self, dimension: int, use_hnsw: bool = True):
        self.dimension = dimension
        self.text_chunks = []

        if use_hnsw:
            # HNSW index for fast approximate search
            self.index = faiss.IndexHNSWFlat(dimension, 32)
            self.index.hnsw.efConstruction = 40
            self.index.hnsw.efSearch = 32
        else:
            # Exact search (fallback)
            self.index = faiss.IndexFlatIP(dimension)

    # -----------------------------------
    # Add embeddings
    # -----------------------------------
    def add_embeddings(self, embeddings: np.ndarray, texts: list[str]):
        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.text_chunks.extend(texts)

    # -----------------------------------
    # Search
    # -----------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 3):
        query_embedding = np.array([query_embedding]).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.text_chunks):
                results.append(self.text_chunks[idx])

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
