import chromadb
import time
import json
import hashlib

from pathlib import Path


# -----------------------------------
# CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "vector_db"

CACHE_COLLECTION = "semantic_cache"

SIMILARITY_THRESHOLD = 0.90


# -----------------------------------
# CONNECT TO CHROMADB
# -----------------------------------

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)


# -----------------------------------
# CREATE CACHE COLLECTION
# -----------------------------------

cache_collection = client.get_or_create_collection(
    name=CACHE_COLLECTION,
    metadata={
        "hnsw:space": "cosine"
    }
)


# -----------------------------------
# CHECK SEMANTIC CACHE
# -----------------------------------

def search_cache(question, embedding_model):

    # Check whether cache is empty
    if cache_collection.count() == 0:
        return None

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    results = cache_collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=1,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    if not results["ids"][0]:
        return None

    distance = results["distances"][0][0]

    similarity = 1 - distance

    if similarity >= SIMILARITY_THRESHOLD:

        metadata = results["metadatas"][0][0]

        return {
            "answer": metadata["answer"],
            "sources": json.loads(
                metadata.get("sources_json", "[]")
            ),
            "similarity": similarity,
            "cache_hit": True
        }

    return None


# -----------------------------------
# SAVE ANSWER TO CACHE
# -----------------------------------

def save_to_cache(
    question,
    answer,
    sources,
    embedding_model
):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    # Generate a stable ID from the question
    cache_id = "cache_" + hashlib.sha256(
        question.strip().lower().encode("utf-8")
    ).hexdigest()

    cache_collection.upsert(
        ids=[cache_id],

        embeddings=question_embedding.tolist(),

        documents=[question],

        metadatas=[{
            "answer": answer,
            "sources_json": json.dumps(sources),
            "created_at": time.time()
        }]
    )

    print("Answer saved to semantic cache!")
