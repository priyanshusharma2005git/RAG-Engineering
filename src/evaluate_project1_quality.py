import pandas as pd
import requests
import json

from pathlib import Path
from src.rag_pipeline import collection


# -----------------------------------
# PATH CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

PROJECT1_FILE = (
    BASE_DIR / "evaluation" / "project1_evaluation_results.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "evaluation" / "project1_answer_quality_results.csv"
)


# -----------------------------------
# LOAD PROJECT 1 RESULTS
# -----------------------------------

df = pd.read_csv(PROJECT1_FILE)

print("Project 1 results loaded:", len(df))


# -----------------------------------
# LOAD PREVIOUS EVALUATIONS
# -----------------------------------

if OUTPUT_FILE.exists():

    previous_df = pd.read_csv(OUTPUT_FILE)

    quality_results = previous_df.to_dict("records")

    completed_questions = set(
        previous_df.loc[
            previous_df["evaluation_status"] == "success",
            "question"
        ]
    )

    print("Previous evaluations loaded:", len(quality_results))
    print("Successfully completed:", len(completed_questions))

else:

    quality_results = []
    completed_questions = set()


# -----------------------------------
# EVALUATION FUNCTION
# -----------------------------------

def evaluate_answer(question, answer, context):

    context_text = "\n\n".join(
        f"CHUNK: {item['chunk_id']}\n{item['text']}"
        for item in context
    )

    prompt = f"""
You are an independent evaluator for a Retrieval Augmented Generation system.

Evaluate the generated answer using ONLY the question and retrieved context.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context_text}

GENERATED ANSWER:
{answer}

Evaluate these three metrics.

1. FAITHFULNESS:
Are factual claims supported by the retrieved context?

2. ANSWER RELEVANCE:
Does the answer directly and completely address the question?

3. CONTEXT RELEVANCE:
Does the retrieved context contain useful information for answering
the question?

SCORING:
1 = Very poor
2 = Poor
3 = Partially satisfactory
4 = Good
5 = Excellent

Evaluate each metric independently.
Do not invent evidence.
Keep explanations short.

Return ONLY valid JSON:

{{
    "faithfulness": {{
        "score": 4,
        "reason": "Explanation.",
        "evidence": "Supporting evidence."
    }},
    "answer_relevance": {{
        "score": 5,
        "reason": "Explanation.",
        "evidence": "Supporting evidence."
    }},
    "context_relevance": {{
        "score": 4,
        "reason": "Explanation.",
        "evidence": "Supporting evidence."
    }}
}}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 512,
                "num_ctx": 3072
            }
        },
        timeout=900
    )

    response.raise_for_status()

    result = response.json()

    return json.loads(result["response"])


# -----------------------------------
# EVALUATE PROJECT 1 ANSWERS
# -----------------------------------

for index, row in df.iterrows():

    question = row["question"]
    answer = row["answer"]

    if question in completed_questions:
        print(f"\nSkipping completed question: {question}")
        continue

    print("\n" + "=" * 60)
    print(f"Evaluating Question {index + 1}/{len(df)}")
    print("Question:", question)
    print("Model:", row["model"])

    try:

        # Retrieve exact original chunks using saved IDs
        chunk_ids = json.loads(row["retrieved_chunk_ids"])

        documents = collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas"]
        )

        context = []

        for i in range(len(documents["ids"])):

            context.append({
                "chunk_id": documents["ids"][i],
                "text": documents["documents"][i]
            })

        if not context:
            raise ValueError("No relevant context retrieved.")

        scores = evaluate_answer(
            question,
            answer,
            context
        )

        result = {
            "question": question,
            "model": row["model"],
            "cache_hit": row["cache_hit"],

            "faithfulness": scores["faithfulness"]["score"],
            "faithfulness_reason": scores["faithfulness"]["reason"],

            "answer_relevance": scores["answer_relevance"]["score"],
            "answer_relevance_reason": scores["answer_relevance"]["reason"],

            "context_relevance": scores["context_relevance"]["score"],
            "context_relevance_reason": scores["context_relevance"]["reason"],

            "evaluation_status": "success",
            "evaluation_error": ""
        }

        print("Faithfulness:", scores["faithfulness"]["score"])
        print("Answer relevance:", scores["answer_relevance"]["score"])
        print("Context relevance:", scores["context_relevance"]["score"])

    except Exception as e:

        result = {
            "question": question,
            "model": row["model"],
            "cache_hit": row["cache_hit"],

            "faithfulness": None,
            "faithfulness_reason": "",

            "answer_relevance": None,
            "answer_relevance_reason": "",

            "context_relevance": None,
            "context_relevance_reason": "",

            "evaluation_status": "failed",
            "evaluation_error": str(e)
        }

        print("Evaluation failed:", e)

    quality_results = [
        r for r in quality_results
        if r["question"] != question
    ]

    quality_results.append(result)

    # Save after every question
    pd.DataFrame(quality_results).to_csv(
        OUTPUT_FILE,
        index=False
    )

    if result["evaluation_status"] == "success":
        completed_questions.add(question)


# -----------------------------------
# FINAL RESULTS
# -----------------------------------

quality_df = pd.DataFrame(quality_results)

successful = quality_df[
    quality_df["evaluation_status"] == "success"
]

print("\n" + "=" * 60)
print("PROJECT 1 ANSWER QUALITY RESULTS")
print("=" * 60)

print("Successful evaluations:", len(successful), "/", len(df))

if not successful.empty:

    metrics = [
        "faithfulness",
        "answer_relevance",
        "context_relevance"
    ]

    for metric in metrics:

        print(
            f"{metric}: {successful[metric].mean():.2f}/5"
        )

print("\nResults saved to:")
print(OUTPUT_FILE)