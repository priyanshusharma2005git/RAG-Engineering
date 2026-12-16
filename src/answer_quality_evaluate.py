import pandas as pd
import requests
import json

from pathlib import Path
from src.rag_pipeline import collection


# -----------------------------------
# PATH CONFIGURATION
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = BASE_DIR / "evaluation" / "evaluation_results.csv"


# -----------------------------------
# LOAD EVALUATION RESULTS
# -----------------------------------

df = pd.read_csv(RESULTS_FILE)

print("Evaluation results loaded:", len(df))


# -----------------------------------
# RETRIEVE CONTEXT USING CHUNK IDS
# -----------------------------------

def get_retrieved_context(chunk_ids):

    if not chunk_ids:
        return []

    result = collection.get(
        ids=chunk_ids,
        include=["documents", "metadatas"]
    )

    context = []

    for chunk_id, document, metadata in zip(
        result["ids"],
        result["documents"],
        result["metadatas"]
    ):

        context.append({
            "chunk_id": chunk_id,
            "text": document,
            "title": metadata.get("title"),
            "category": metadata.get("category"),
            "source": metadata.get("source")
        })

    return context

# -------------------
# EVALUATION FUNCTION
# -------------------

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
Check whether the answer's factual claims are supported by the retrieved context.
Penalize unsupported claims and hallucinations.

2. ANSWER RELEVANCE:
Check whether the answer directly and completely addresses the question.

3. CONTEXT RELEVANCE:
Check whether the retrieved context contains useful information for answering
the question. Consider irrelevant chunks when assigning the score.

SCORING:
1 = Very poor
2 = Poor
3 = Partially satisfactory
4 = Good
5 = Excellent

IMPORTANT:
- Evaluate each metric independently.
- Do not automatically assign the same score to every metric.
- Do not give high scores without evidence.
- Be objective and specific.
- Keep explanations short.
- Do not invent evidence.

Return ONLY valid JSON using this structure:

{{
    "faithfulness": {{
        "score": 4,
        "reason": "Explanation of the score.",
        "evidence": "Supporting text from the retrieved context."
    }},
    "answer_relevance": {{
        "score": 5,
        "reason": "Explanation of the score.",
        "evidence": "Part of the answer that addresses the question."
    }},
    "context_relevance": {{
        "score": 4,
        "reason": "Explanation of the score.",
        "evidence": "Relevant information found in the retrieved context."
    }}
}}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False,
            "format": "json"
        },
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    return json.loads(result["response"])

# -----------------------------------
# EVALUATE ALL ANSWERS
# -----------------------------------

quality_results = []

for index, row in df.iterrows():

    question = row["question"]
    answer = row["answer"]

    print("\n" + "=" * 60)
    print(f"Evaluating Question {index + 1}")
    print("Question:", question)

    try:

        # Get original retrieved chunk IDs
        chunk_ids = [
            chunk_id.strip()
            for chunk_id in str(row["retrieved_chunk_ids"]).split(",")
            if chunk_id.strip()
        ]

        # Retrieve original context from ChromaDB
        context = get_retrieved_context(chunk_ids)

        # Evaluate answer quality using Ollama
        scores = evaluate_answer(
            question,
            answer,
            context
        )

        result = {
            "question": question,

            "faithfulness": scores["faithfulness"]["score"],
            "faithfulness_reason": scores["faithfulness"]["reason"],
            "faithfulness_evidence": scores["faithfulness"]["evidence"],

            "answer_relevance": scores["answer_relevance"]["score"],
            "answer_relevance_reason": scores["answer_relevance"]["reason"],
            "answer_relevance_evidence": scores["answer_relevance"]["evidence"],

            "context_relevance": scores["context_relevance"]["score"],
            "context_relevance_reason": scores["context_relevance"]["reason"],
            "context_relevance_evidence": scores["context_relevance"]["evidence"],

            "evaluation_status": "success",
            "evaluation_error": ""
        }

        print("Faithfulness:", scores["faithfulness"])
        print("Answer Relevance:", scores["answer_relevance"])
        print("Context Relevance:", scores["context_relevance"])

    except Exception as e:

        result = {
            "question": question,
            "faithfulness": None,
            "answer_relevance": None,
            "context_relevance": None,
            "evaluation_status": "failed",
            "evaluation_error": str(e)
        }

        print("Evaluation failed:", e)

    quality_results.append(result)


# -----------------------------------
# SAVE RESULTS
# -----------------------------------

quality_df = pd.DataFrame(quality_results)

OUTPUT_FILE = BASE_DIR / "evaluation" / "answer_quality_results.csv"

quality_df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 60)
print("ANSWER QUALITY EVALUATION COMPLETED")
print("=" * 60)

print("\nResults:")
print(quality_df)

successful = quality_df[
    quality_df["evaluation_status"] == "success"
]

if not successful.empty:

    print("\nAVERAGE QUALITY SCORES")

    metrics = [
        "faithfulness",
        "answer_relevance",
        "context_relevance"
    ]

    for metric in metrics:

        average = successful[metric].mean()

        print(
            f"{metric}: {average:.2f}/5"
        )