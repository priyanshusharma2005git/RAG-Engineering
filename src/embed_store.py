import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# -----------------------------------
# PATH CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "corpus" / "chunks.jsonl"

DB_PATH = BASE_DIR / "vector_db"

COLLECTION_NAME = "rag_documents"


# -----------------------------------
# MODEL CONFIGURATION
# -----------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 64


# -----------------------------------
# LOAD CHUNKS
# -----------------------------------

def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    print(f"Total chunks loaded: {len(chunks)}")

    return chunks


# -----------------------------------
# INITIALIZE EMBEDDING MODEL
# -----------------------------------

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    return model


# -----------------------------------
# INITIALIZE CHROMADB
# -----------------------------------

def initialize_database():

    print("\nInitializing ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    # Rebuild the collection to avoid stale
    # or duplicate records on repeated runs.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("ChromaDB initialized successfully!")

    return collection


# -----------------------------------
# GENERATE AND STORE EMBEDDINGS
# -----------------------------------

def generate_embeddings(chunks, model, collection):

    total_chunks = len(chunks)

    print("\nGenerating embeddings...")

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            item["text"]
            for item in batch
        ]

        ids = [
            item["chunk_id"]
            for item in batch
        ]

        metadatas = [
            {
                "doc_id": str(item["doc_id"]),
                "title": str(item["title"]),
                "category": str(item["category"]),
                "source": str(item["source"])
            }
            for item in batch
        ]

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        completed = min(start + BATCH_SIZE, total_chunks)

        print(f"Processed {completed}/{total_chunks} chunks")

    print("\nAll embeddings stored successfully!")


# -----------------------------------
# SEMANTIC SEARCH
# -----------------------------------

def semantic_search(query, model, collection, top_k=5):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count())
    )

    print("\n" + "=" * 60)
    print(f"QUERY: {query}")
    print("=" * 60)

    for index, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        print(f"\nResult {index + 1}")

        print(f"Title: {metadata['title']}")

        print(f"Category: {metadata['category']}")

        print(f"Source: {metadata['source']}")

        print(f"Cosine distance: {distance:.4f}")

        print(f"Content: {document[:500]}...")

        print("-" * 60)


# -----------------------------------
# MAIN FUNCTION
# -----------------------------------

def main():

    chunks = load_chunks()

    if not chunks:
        print("No chunks found. Run chunking.py first.")
        return

    model = load_embedding_model()

    collection = initialize_database()

    generate_embeddings(
        chunks,
        model,
        collection
    )

    print("\nTotal records in ChromaDB:", collection.count())

    # Test semantic search
    semantic_search(
        query="How can I create an API using Python?",
        model=model,
        collection=collection,
        top_k=5
    )

    print("\nEmbedding and vector storage completed!")


if __name__ == "__main__":
    main()