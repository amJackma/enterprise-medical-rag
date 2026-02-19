from typing import List


class TextChunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_texts(self, documents: List[str]) -> List[str]:
        """
        Split documents into overlapping chunks.
        """
        chunks = []

        for doc in documents:
            start = 0
            doc_length = len(doc)

            while start < doc_length:
                end = start + self.chunk_size
                chunk = doc[start:end]
                chunks.append(chunk)

                start += self.chunk_size - self.chunk_overlap

        return chunks
