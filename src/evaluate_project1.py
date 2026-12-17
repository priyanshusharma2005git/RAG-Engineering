import json
import time
import pandas as pd
import numpy as np

from pathlib import Path

from src.rag_pipeline import (
    LLM_MODEL,
    embedding_model,
    retrieve_documents,
    build_context,
    generate_answer
)

from src.semantic_cache import (
    cache_collection,
    search_cache,
    save_to_cache
)

from src.router import route_question


# -----------------------------------
# CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "evaluation" / "questions.json"

BASELINE_FILE = BASE_DIR / "evaluation" / "evaluation_results.csv"

OUTPUT_FILE = BASE_DIR / "evaluation" / "project1_evaluation_results.csv"

REPORT_FILE = BASE_DIR / "evaluation" / "project1_evaluation_report.md"


# -----------------------------------
# LOAD QUESTIONS
# -----------------------------------

with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

print("Total evaluation questions:", len(questions))


# -----------------------------------
# LOAD BASELINE RESULTS
# -----------------------------------

baseline_df = pd.read_csv(BASELINE_FILE)

print("Baseline evaluation loaded!")


# -----------------------------------
# PROJECT 1: COLD CACHE TEST
# -----------------------------------

RESULTS_FILE = (
    BASE_DIR / "evaluation" / "project1_evaluation_results.csv"
)

if RESULTS_FILE.exists():

    existing_df = pd.read_csv(RESULTS_FILE)

    project1_results = existing_df.to_dict("records")

    completed_questions = {
        row["question"]
        for row in project1_results
    }

    print("Existing results loaded:", len(project1_results))

else:

    project1_results = []
    completed_questions = set()

is_resuming = len(project1_results) > 0

print("\nStarting Project 1 evaluation...")
print("=" * 60)

for index, item in enumerate(questions):

    question = item["question"]

    if question in completed_questions:
        print("Already evaluated. Skipping...")
        continue

    print(f"\nQuestion {index + 1}/{len(questions)}")
    print(question)

    total_start = time.perf_counter()

    documents = []

    # Check cache
    cache_start = time.perf_counter()

    # Only check cache when this is a resumed evaluation
    if completed_questions:
        if is_resuming:
            cached_result = search_cache(
                question,
                embedding_model
            )
        else:
            cached_result = None
    else:
        cached_result = None

    cache_latency = time.perf_counter() - cache_start

    cache_hit = cached_result is not None

    if cache_hit:

        answer = cached_result["answer"]
        sources = cached_result["sources"]

        retrieved_chunk_ids = [
            source["chunk_id"]
            for source in sources
            if "chunk_id" in source
        ]

        selected_model = "cached"
        route = "semantic_cache"

        retrieval_latency = cache_latency
        generation_latency = 0

        input_tokens = 0
        output_tokens = 0

    else:

        # Model routing
        routing = route_question(question)

        selected_model = routing["model"]
        route = routing["route"]

        # Retrieval
        retrieval_start = time.perf_counter()

        documents = retrieve_documents(question)

        retrieved_chunk_ids = [
            doc["chunk_id"] for doc in documents
        ]
        retrieval_latency = (
            time.perf_counter() - retrieval_start
        )

        if not documents:

            answer = "No relevant documentation found."
            sources = []

            generation_latency = 0
            input_tokens = 0
            output_tokens = 0

        else:

            # Build context
            context = build_context(documents)

            # Generate answer
            generation_start = time.perf_counter()

            answer, metadata = generate_answer(
                question,
                context,
                model=selected_model,
                return_metadata=True
            )

            generation_latency = (
                time.perf_counter() - generation_start
            )

            input_tokens = metadata["input_tokens"]
            output_tokens = metadata["output_tokens"]

            # Build sources
            sources = []

            for document in documents:

                sources.append({
                    "chunk_id": document["chunk_id"],
                    "title": document["title"],
                    "category": document["category"],
                    "source": document["source"]
                })

            # Save answer
            save_to_cache(
                question,
                answer,
                sources,
                embedding_model
            )

    total_latency = time.perf_counter() - total_start

    result = {
    "question": question,
    "cache_hit": cache_hit,
    "model": selected_model,
    "route": route,
    "retrieval_latency_ms": round(
        retrieval_latency * 1000, 2
    ),
    "generation_latency_ms": round(
        generation_latency * 1000, 2
    ),
    "total_latency_ms": round(
        total_latency * 1000, 2
    ),
    "input_tokens": input_tokens,
    "output_tokens": output_tokens,
    "answer": answer,

    "retrieved_chunk_ids": json.dumps(
        retrieved_chunk_ids
    )
    }

    project1_results.append(result)

    pd.DataFrame(project1_results).to_csv(
        RESULTS_FILE,
        index=False
    )

    completed_questions.add(question)

    print("Progress saved!")

    print("Model:", selected_model)
    print("Route:", route)
    print("Cache hit:", cache_hit)
    print("Total latency:", round(total_latency, 2), "seconds")


# -----------------------------------
# SAVE PROJECT 1 RESULTS
# -----------------------------------

project1_df = pd.DataFrame(project1_results)

project1_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nProject 1 results saved!")


# -----------------------------------
# PROJECT 1: WARM CACHE TEST
# -----------------------------------

print("\nTesting warm semantic cache...")

warm_cache_latencies = []
warm_cache_hits = 0

for item in questions:

    start = time.perf_counter()

    result = search_cache(
        item["question"],
        embedding_model
    )

    latency = time.perf_counter() - start

    warm_cache_latencies.append(latency * 1000)

    if result:
        warm_cache_hits += 1


# -----------------------------------
# PERFORMANCE COMPARISON
# -----------------------------------

def calculate_metrics(dataframe):

    return {
        "average_retrieval_ms":
            dataframe["retrieval_latency_ms"].mean(),

        "average_generation_ms":
            dataframe["generation_latency_ms"].mean(),

        "average_total_ms":
            dataframe["total_latency_ms"].mean(),

        "p95_total_ms":
            dataframe["total_latency_ms"].quantile(0.95)
    }


baseline_metrics = calculate_metrics(baseline_df)

project1_metrics = calculate_metrics(project1_df)


# -----------------------------------
# DISPLAY RESULTS
# -----------------------------------

print("\n")
print("=" * 60)
print("PROJECT 1 FINAL EVALUATION")
print("=" * 60)

print("\nBASELINE RAG")

for key, value in baseline_metrics.items():
    print(key, ":", round(value, 2))


print("\nPROJECT 1")

for key, value in project1_metrics.items():
    print(key, ":", round(value, 2))


print("\nWARM CACHE PERFORMANCE")

print(
    "Cache hits:",
    warm_cache_hits,
    "/",
    len(questions)
)

print(
    "Cache hit rate:",
    round(warm_cache_hits / len(questions) * 100, 2),
    "%"
)

print(
    "Average cache lookup latency:",
    round(np.mean(warm_cache_latencies), 2),
    "ms"
)


# -----------------------------------
# LATENCY IMPROVEMENT
# -----------------------------------

baseline_latency = baseline_metrics["average_total_ms"]

project1_latency = project1_metrics["average_total_ms"]

improvement = (
    (baseline_latency - project1_latency)
    / baseline_latency
) * 100

print("\nCOLD CACHE LATENCY IMPROVEMENT")

print(round(improvement, 2), "%")


# -----------------------------------
# GENERATE REPORT
# -----------------------------------

report = f"""
# Project 1 Evaluation Report

## Baseline RAG vs Semantic Caching and Model Routing

### Dataset

- Total questions: {len(questions)}
- Baseline results: Existing baseline evaluation
- Project 1 results: Fresh cache evaluation

### Performance Comparison

| Metric | Baseline RAG | Project 1 |
|---|---:|---:|
| Average retrieval latency (ms) | {baseline_metrics['average_retrieval_ms']:.2f} | {project1_metrics['average_retrieval_ms']:.2f} |
| Average generation latency (ms) | {baseline_metrics['average_generation_ms']:.2f} | {project1_metrics['average_generation_ms']:.2f} |
| Average total latency (ms) | {baseline_latency:.2f} | {project1_latency:.2f} |
| P95 total latency (ms) | {baseline_metrics['p95_total_ms']:.2f} | {project1_metrics['p95_total_ms']:.2f} |

### Semantic Cache Performance

- Warm cache hits: {warm_cache_hits}/{len(questions)}
- Warm cache hit rate: {warm_cache_hits / len(questions) * 100:.2f}%
- Average cache lookup latency: {np.mean(warm_cache_latencies):.2f} ms

### Cold Cache Latency Improvement

{improvement:.2f}%

### Model Routing

{project1_df['model'].value_counts().to_string()}

### Notes

- Project 1 cold-cache results measure initial generation and retrieval.
- Warm-cache results measure repeated queries.
- Baseline results are reused from the existing evaluation.
- Answer quality has not yet been re-evaluated for Project 1.
- Results depend on local hardware and model loading state.
"""

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write(report)


print("\nEvaluation report saved!")
print(REPORT_FILE)

print("\nPROJECT 1 EVALUATION COMPLETED!")