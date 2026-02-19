import os

from src.utils import load_config, ensure_directories
from src.ingest import DataIngestor
from src.chunking import TextChunker
from src.embeddings import EmbeddingModel
from src.vectorstore import VectorStore
from src.retriever import Retriever
from src.llm import LocalLLM
from src.reranker import Reranker
from src.rag_pipeline import RAGPipeline


def main():
    config = load_config()

    ensure_directories(["data/processed"])

    index_path = "data/processed/faiss.index"
    metadata_path = "data/processed/chunks.pkl"

    # ---------------------------------------------------
    # 1️⃣ Embedding Model
    # ---------------------------------------------------
    embedding_model = EmbeddingModel(
        model_name=config["embedding"]["model_name"],
        normalize=config["embedding"]["normalize"],
        device=config["embedding"].get("device", "cpu"),
    )

    vector_store = None

    # ---------------------------------------------------
    # 2️⃣ Load or Build Index (HNSW)
    # ---------------------------------------------------
    if os.path.exists(index_path) and os.path.exists(metadata_path):
        try:
            print("Loading existing FAISS index...")
            vector_store = VectorStore(
                dimension=embedding_model.get_dimension(),
                use_hnsw=True
            )
            vector_store.load(index_path, metadata_path)
        except Exception:
            print("Existing index corrupted. Rebuilding...")
            os.remove(index_path)
            os.remove(metadata_path)
            vector_store = None

    if vector_store is None:
        print("Building FAISS index...")

        hf_path = (
            "hf://datasets/lavita/ChatDoctor-HealthCareMagic-100k/"
            "data/train-00000-of-00001-5e7cb295b9cff0bf.parquet"
        )

        ingestor = DataIngestor(hf_path)

        max_rows = config.get("dataset", {}).get("max_rows", 2000)
        df = ingestor.load_data(max_rows=max_rows)

        documents = ingestor.prepare_documents(df)

        chunker = TextChunker(
            chunk_size=config["chunking"]["chunk_size"],
            chunk_overlap=config["chunking"]["chunk_overlap"],
        )

        chunks = chunker.chunk_texts(documents)

        # Incremental embedding for memory efficiency
        dimension = embedding_model.get_dimension()
        vector_store = VectorStore(dimension=dimension, use_hnsw=True)

        batch_size = 128
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            embeddings = embedding_model.embed_texts(batch_chunks)
            vector_store.add_embeddings(embeddings, batch_chunks)

        vector_store.save(index_path, metadata_path)

    # ---------------------------------------------------
    # 3️⃣ Retriever + Reranker + LLM
    # ---------------------------------------------------
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        top_k=config["retrieval"]["top_k"],
    )

    reranker = Reranker(
        model_name=config["reranker"]["model_name"]
    )

    llm = LocalLLM(
        model_name=config["llm"]["model_name"],
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"],
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        llm=llm,
        reranker=reranker
    )

    print("\nEnterprise Medical RAG Ready.")
    print("Available roles: admin | doctor | analyst | public")
    print("Type 'exit' to quit.\n")

    # ---------------------------------------------------
    # 4️⃣ CLI Loop (Role-aware)
    # ---------------------------------------------------
    while True:
        user_role = input("Enter role: ").strip().lower()

        if user_role == "exit":
            break

        query = input("You: ").strip()

        if query.lower() == "exit":
            break

        try:
            response = pipeline.run(query, user_role=user_role)
            print("\nDoctorBot Response:")
            print(response)
            print("-" * 60)

        except Exception as e:
            print(f"\nError: {e}")
            print("-" * 60)


if __name__ == "__main__":
    main()
