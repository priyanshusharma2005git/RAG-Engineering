import requests
import chromadb
import time

from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.monitoring.request_logger import log_request
from src.semantic_cache import search_cache, save_to_cache


# -----------------------------------
# CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "vector_db"

COLLECTION_NAME = "rag_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LLM_MODEL = "llama3.2:3b"

OLLAMA_URL = "http://localhost:11434/api/chat"

TOP_K = 5


# -----------------------------------
# INITIALIZE EMBEDDING MODEL
# -----------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded!")


# -----------------------------------
# CONNECT TO CHROMADB
# -----------------------------------

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

try:
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

except Exception as error:

    raise RuntimeError(
        "ChromaDB collection not found. "
        "Run embed_store.py first."
    ) from error


if collection.count() == 0:

    raise RuntimeError(
        "ChromaDB collection is empty. "
        "Run embed_store.py first."
    )


print(f"Connected! Documents: {collection.count()}")


# -----------------------------------
# RETRIEVAL
# -----------------------------------

def retrieve_documents(question, top_k=TOP_K):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    for index, document in enumerate(
        results["documents"][0]
    ):

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        chunk_id = results["ids"][0][index]

        retrieved_documents.append({

            "chunk_id": chunk_id,

            "doc_id": metadata["doc_id"],

            "text": document,

            "title": metadata["title"],

            "category": metadata["category"],

            "source": metadata["source"],

            "distance": distance

        })

    return retrieved_documents


# -----------------------------------
# BUILD CONTEXT
# -----------------------------------

def build_context(documents):

    context = ""

    for index, document in enumerate(documents):

        context += f"""
SOURCE [{index + 1}]

Title: {document['title']}

Category: {document['category']}

Content:
{document['text']}

-----------------------------------
"""

    return context


# -----------------------------------
# GENERATE ANSWER USING OLLAMA
# -----------------------------------

def generate_answer(question, context, return_metadata=False):

    system_prompt = """
You are a technical documentation assistant.

Answer the user's question using only the
provided documentation context.

Instructions:

1. Give clear and technically correct answers.
2. Explain concepts in beginner-friendly language.
3. Do not invent information that is not in the context.
4. If the context does not contain enough information,
   clearly say that you could not find sufficient
   information in the documentation.
5. Cite sources using their source numbers,
   for example [1], [2].
6. Do not create fake URLs or references.
"""

    user_prompt = f"""
DOCUMENTATION CONTEXT:

{context}

USER QUESTION:

{question}

Provide a helpful answer with source citations.
"""

    payload = {

        "model": LLM_MODEL,

        "messages": [

            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        "stream": False,

        "options": {
            "temperature": 0.2
        }

    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    answer = result["message"]["content"]

    # Collect Ollama statistics

    metadata = {

        "input_tokens": result.get(
            "prompt_eval_count", 0
        ),

        "output_tokens": result.get(
            "eval_count", 0
        ),

        "ollama_duration": result.get(
            "total_duration", 0
        )

    }

    if return_metadata:

        return answer, metadata

    return answer


# -----------------------------------
# COMPLETE RAG PIPELINE
# -----------------------------------

def ask_question(question):

    print("UPDATED RAG PIPELINE IS RUNNING")

    # -----------------------------
    # INITIALIZE METRICS
    # -----------------------------

    retrieval_latency = 0
    generation_latency = 0
    total_start = time.perf_counter()

    input_tokens = 0
    output_tokens = 0

    status = "success"
    cache_hit = False
    route = "baseline"

    try:

        # -----------------------------
        # SEMANTIC CACHE CHECK
        # -----------------------------

        print("\nChecking semantic cache...")

        cache_start = time.perf_counter()

        cached_result = search_cache(
            question,
            embedding_model
        )

        retrieval_latency = (
            time.perf_counter() - cache_start
        )

        # CACHE HIT
        if cached_result:

            print("\nCACHE HIT!")

            cache_hit = True
            route = "semantic_cache"

            result = {
                "question": question,
                "answer": cached_result["answer"],
                "sources": cached_result["sources"]
            }

            print(
                f"Similarity: {cached_result['similarity']:.4f}"
            )

            return result

        # CACHE MISS
        print("\nCACHE MISS!")

        # -----------------------------
        # RETRIEVAL
        # -----------------------------

        print("\nRetrieving relevant documents...")

        retrieval_start = time.perf_counter()

        documents = retrieve_documents(question)

        retrieval_latency += (
            time.perf_counter() - retrieval_start
        )

        if not documents:

            status = "no_documents"

            return {
                "question": question,
                "answer": "No relevant documentation was found.",
                "sources": []
            }

        # -----------------------------
        # BUILD CONTEXT
        # -----------------------------

        context = build_context(documents)

        # -----------------------------
        # GENERATION
        # -----------------------------

        print("Generating answer...")

        generation_start = time.perf_counter()

        answer, metadata = generate_answer(
            question,
            context,
            return_metadata=True
        )

        generation_latency = (
            time.perf_counter() - generation_start
        )

        input_tokens = metadata["input_tokens"]
        output_tokens = metadata["output_tokens"]

        # -----------------------------
        # BUILD SOURCES
        # -----------------------------

        sources = []

        for index, document in enumerate(documents):

            sources.append({

                "source_number": index + 1,

                "title": document["title"],

                "category": document["category"],

                "source": document["source"],

                "distance": round(
                    document["distance"], 4
                )

            })

        # -----------------------------
        # SAVE ANSWER TO CACHE
        # -----------------------------

        try:

            save_to_cache(
                question,
                answer,
                sources,
                embedding_model
            )

        except Exception as cache_error:

            print(
                f"Cache saving failed: {cache_error}"
            )

        # -----------------------------
        # FINAL RESPONSE
        # -----------------------------

        result = {

            "question": question,

            "answer": answer,

            "sources": sources

        }

        return result

    except Exception:

        status = "failed"

        raise

    finally:

        # -----------------------------
        # TOTAL LATENCY
        # -----------------------------

        total_latency = (
            time.perf_counter() - total_start
        )

        # -----------------------------
        # REQUEST LOGGING
        # -----------------------------

        try:

            log_request(

                question=question,

                model=LLM_MODEL,

                cache_hit=cache_hit,

                route=route,

                retrieval_latency=round(
                    retrieval_latency, 4
                ),

                generation_latency=round(
                    generation_latency, 4
                ),

                total_latency=round(
                    total_latency, 4
                ),

                input_tokens=input_tokens,

                output_tokens=output_tokens,

                estimated_cost=0,

                status=status

            )

            print("\nREQUEST METRICS")

            print("------------------------------")

            print(
                f"Cache hit: {cache_hit}"
            )

            print(
                f"Route: {route}"
            )

            print(
                f"Retrieval latency: {retrieval_latency:.4f}s"
            )

            print(
                f"Generation latency: {generation_latency:.4f}s"
            )

            print(
                f"Total latency: {total_latency:.4f}s"
            )

            print(
                f"Input tokens: {input_tokens}"
            )

            print(
                f"Output tokens: {output_tokens}"
            )

            print(
                f"Status: {status}"
            )

        except Exception as logging_error:

            print(
                f"Logging failed: {logging_error}"
            )


# -----------------------------------
# MAIN FUNCTION
# -----------------------------------

if __name__ == "__main__":

    print("\nRAG ENGINEERING SYSTEM")

    print("=" * 50)

    while True:

        question = input(
            "\nEnter your question (or type 'exit'): "
        )

        if question.lower() == "exit":
            break

        if not question.strip():
            continue

        try:

            result = ask_question(question)

            print("\nANSWER")
            print("=" * 50)

            print(result["answer"])

            print("\nSOURCES")
            print("=" * 50)

            for source in result["sources"]:

                print(
                    f"\n[{source['source_number']}] "
                    f"{source['title']}"
                )

                print(f"Category: {source['category']}")

                print(f"URL: {source['source']}")

                print(
                    f"Distance: {source['distance']}"
                )

        except requests.exceptions.ConnectionError:

            print(
                "\nCannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        except requests.exceptions.RequestException as error:

            print(f"\nOllama API error: {error}")

        except Exception as error:

            print(f"\nError: {error}")