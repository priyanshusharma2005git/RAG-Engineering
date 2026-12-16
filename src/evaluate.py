import json
import csv
import time
import argparse

from pathlib import Path
from statistics import mean

from src.rag_pipeline import (
    retrieve_documents,
    build_context,
    generate_answer
)


# -----------------------------------
# PATH CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluation"

QUESTIONS_FILE = EVALUATION_DIR / "questions.json"

RELEVANCE_FILE = EVALUATION_DIR / "relevance_judgments.json"

RESULTS_FILE = EVALUATION_DIR / "evaluation_results.csv"


# -----------------------------------
# CONFIGURATION
# -----------------------------------

TOP_K = 5


# -----------------------------------
# CSV COLUMNS
# -----------------------------------

FIELDNAMES = [
    "question_id",
    "question",
    "expected_category",
    "retrieved_categories",
    "retrieved_chunk_ids",
    "relevant_retrieved_chunk_ids",
    "retrieval_status",
    "retrieval_hit",
    "reciprocal_rank",
    "precision_at_5",
    "recall_at_5",
    "retrieval_latency_ms",
    "generation_status",
    "generation_latency_ms",
    "total_latency_ms",
    "answer",
    "retrieval_error",
    "generation_error",
    "answer_correctness",
    "faithfulness"
]


# -----------------------------------
# LOAD EVALUATION DATA
# -----------------------------------

def load_questions():

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:

        questions = json.load(file)

    print(f"Evaluation questions loaded: {len(questions)}")

    return questions


def load_relevance_judgments():

    with open(RELEVANCE_FILE, "r", encoding="utf-8") as file:

        judgments = json.load(file)

    relevance_map = {

        item["question_id"]: set(item["relevant_chunk_ids"])

        for item in judgments

    }

    print(f"Relevance judgments loaded: {len(relevance_map)}")

    return relevance_map


# -----------------------------------
# EVALUATE SINGLE QUESTION
# -----------------------------------

def evaluate_question(
    item,
    index,
    relevance_map,
    retrieval_only=False
):

    question = item["question"]

    expected_category = item["expected_category"]

    relevant_chunk_ids = relevance_map.get(index, set())

    print(f"\nEvaluating question {index}")

    print(f"Question: {question}")


    # --------------------------------
    # INITIALIZE RESULT
    # --------------------------------

    result = {

        "question_id": index,
        "question": question,
        "expected_category": expected_category,
        "retrieved_categories": "",
        "retrieved_chunk_ids": "",
        "relevant_retrieved_chunk_ids": "",
        "retrieval_status": "pending",
        "retrieval_hit": "",
        "reciprocal_rank": "",
        "precision_at_5": "",
        "recall_at_5": "",
        "retrieval_latency_ms": "",
        "generation_status": "not_started",
        "generation_latency_ms": "",
        "total_latency_ms": "",
        "answer": "",
        "retrieval_error": "",
        "generation_error": "",
        "answer_correctness": "",
        "faithfulness": ""

    }


    # --------------------------------
    # RETRIEVAL
    # --------------------------------

    retrieval_start = time.perf_counter()

    try:

        documents = retrieve_documents(
            question,
            top_k=TOP_K
        )

        retrieval_end = time.perf_counter()

        retrieval_latency = (
            retrieval_end - retrieval_start
        ) * 1000

        result["retrieval_status"] = "success"

        result["retrieval_latency_ms"] = round(
            retrieval_latency, 2
        )

    except Exception as error:

        retrieval_end = time.perf_counter()

        retrieval_latency = (
            retrieval_end - retrieval_start
        ) * 1000

        result["retrieval_status"] = "failed"

        result["retrieval_latency_ms"] = round(
            retrieval_latency, 2
        )

        result["retrieval_error"] = str(error)

        result["generation_status"] = "skipped"

        print(f"Retrieval failed: {error}")

        return result


    # --------------------------------
    # RETRIEVED CHUNK INFORMATION
    # --------------------------------

    retrieved_categories = [

        document["category"]

        for document in documents

    ]

    retrieved_chunk_ids = [

        document["chunk_id"]

        for document in documents

    ]


    # --------------------------------
    # CATEGORY-BASED METRICS
    # --------------------------------

    relevant_ranks = [

        rank

        for rank, document in enumerate(
            documents,
            start=1
        )

        if document["category"] == expected_category

    ]

    hit = len(relevant_ranks) > 0

    reciprocal_rank = (

        1 / relevant_ranks[0]

        if relevant_ranks

        else 0

    )

    result["retrieved_categories"] = ", ".join(
        retrieved_categories
    )

    result["retrieval_hit"] = int(hit)

    result["reciprocal_rank"] = round(
        reciprocal_rank, 4
    )


    # --------------------------------
    # CHUNK-LEVEL METRICS
    # --------------------------------

    relevant_retrieved_ids = [

        chunk_id

        for chunk_id in retrieved_chunk_ids

        if chunk_id in relevant_chunk_ids

    ]

    relevant_retrieved_count = len(
        relevant_retrieved_ids
    )

    result["retrieved_chunk_ids"] = ", ".join(
        retrieved_chunk_ids
    )

    result["relevant_retrieved_chunk_ids"] = ", ".join(
        relevant_retrieved_ids
    )

    if relevant_chunk_ids:

        precision = relevant_retrieved_count / TOP_K

        recall = (
            relevant_retrieved_count /
            len(relevant_chunk_ids)
        )

        result["precision_at_5"] = round(
            precision, 4
        )

        result["recall_at_5"] = round(
            recall, 4
        )


    # --------------------------------
    # PRINT RETRIEVAL RESULTS
    # --------------------------------

    print(f"Retrieved chunks: {len(documents)}")

    print(f"Relevant chunks retrieved: {relevant_retrieved_count}")

    if result["precision_at_5"] != "":

        print(
            f"Precision@5: {result['precision_at_5']:.2%}"
        )

        print(
            f"Recall@5: {result['recall_at_5']:.2%}"
        )


    # --------------------------------
    # RETRIEVAL-ONLY MODE
    # --------------------------------

    if retrieval_only:

        result["generation_status"] = "skipped"

        result["total_latency_ms"] = round(
            retrieval_latency, 2
        )

        return result


    # --------------------------------
    # GENERATE ANSWER
    # --------------------------------

    if not documents:

        result["generation_status"] = "skipped"

        result["answer"] = "No relevant documents retrieved."

        result["total_latency_ms"] = round(
            retrieval_latency, 2
        )

        return result


    generation_start = time.perf_counter()

    try:

        context = build_context(documents)

        answer = generate_answer(
            question,
            context
        )

        generation_end = time.perf_counter()

        generation_latency = (
            generation_end - generation_start
        ) * 1000

        result["generation_status"] = "success"

        result["generation_latency_ms"] = round(
            generation_latency, 2
        )

        result["answer"] = answer

        result["total_latency_ms"] = round(
            retrieval_latency + generation_latency, 2
        )


    except Exception as error:

        generation_end = time.perf_counter()

        generation_latency = (
            generation_end - generation_start
        ) * 1000

        result["generation_status"] = "failed"

        result["generation_latency_ms"] = round(
            generation_latency, 2
        )

        result["generation_error"] = str(error)

        result["answer"] = "Answer generation failed."

        print(f"Generation failed: {error}")


    # --------------------------------
    # PRINT GENERATION RESULTS
    # --------------------------------

    print(
        f"Generation status: {result['generation_status']}"
    )

    if result["generation_latency_ms"] != "":

        print(
            f"Generation latency: "
            f"{result['generation_latency_ms']} ms"
        )

    return result


# -----------------------------------
# SAVE RESULTS
# -----------------------------------

def save_results(results):

    if not results:

        print("No results to save.")

        return

    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()

        writer.writerows(results)

    print(f"\nResults saved to: {RESULTS_FILE}")


# -----------------------------------
# GENERATE SUMMARY
# -----------------------------------

def generate_summary(results, total_questions):

    successful_retrievals = [

        result

        for result in results

        if result["retrieval_status"] == "success"

    ]

    successful_generations = [

        result

        for result in results

        if result["generation_status"] == "success"

    ]

    judged_retrievals = [

        result

        for result in successful_retrievals

        if result["precision_at_5"] != ""

    ]


    # --------------------------------
    # RETRIEVAL METRICS
    # --------------------------------

    if successful_retrievals:

        hit_rate = mean(
            result["retrieval_hit"]
            for result in successful_retrievals
        )

        mrr = mean(
            result["reciprocal_rank"]
            for result in successful_retrievals
        )

        avg_retrieval_latency = mean(
            result["retrieval_latency_ms"]
            for result in successful_retrievals
        )

    else:

        hit_rate = 0
        mrr = 0
        avg_retrieval_latency = 0


    # --------------------------------
    # PRECISION AND RECALL
    # --------------------------------

    if judged_retrievals:

        avg_precision = mean(
            result["precision_at_5"]
            for result in judged_retrievals
        )

        avg_recall = mean(
            result["recall_at_5"]
            for result in judged_retrievals
        )

    else:

        avg_precision = 0
        avg_recall = 0


    # --------------------------------
    # GENERATION METRICS
    # --------------------------------

    if successful_generations:

        avg_generation_latency = mean(
            result["generation_latency_ms"]
            for result in successful_generations
        )

        avg_total_latency = mean(
            result["total_latency_ms"]
            for result in successful_generations
        )

    else:

        avg_generation_latency = 0
        avg_total_latency = 0


    # --------------------------------
    # PRINT REPORT
    # --------------------------------

    print("\n" + "=" * 55)

    print("RAG EVALUATION REPORT")

    print("=" * 55)

    print(f"Total Questions: {total_questions}")

    print(f"Questions Recorded: {len(results)}")

    print(f"Successful Retrievals: {len(successful_retrievals)}")

    print(f"Successful Generations: {len(successful_generations)}")

    print(f"Judged Retrievals: {len(judged_retrievals)}")

    print(f"Retrieval Hit Rate: {hit_rate:.2%}")

    print(f"Mean Reciprocal Rank: {mrr:.4f}")

    print(f"Average Precision@5: {avg_precision:.2%}")

    print(f"Average Recall@5: {avg_recall:.2%}")

    print(
        f"Average Retrieval Latency: "
        f"{avg_retrieval_latency:.2f} ms"
    )

    print(
        f"Average Generation Latency: "
        f"{avg_generation_latency:.2f} ms"
    )

    print(
        f"Average Total Latency: "
        f"{avg_total_latency:.2f} ms"
    )

    print("=" * 55)


# -----------------------------------
# MAIN
# -----------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval without generating LLM answers"
    )

    args = parser.parse_args()

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    questions = load_questions()

    relevance_map = load_relevance_judgments()

    results = []

    for index, item in enumerate(
        questions,
        start=1
    ):

        result = evaluate_question(
            item,
            index,
            relevance_map,
            retrieval_only=args.retrieval_only
        )

        results.append(result)

    save_results(results)

    generate_summary(
        results,
        len(questions)
    )


if __name__ == "__main__":

    main()