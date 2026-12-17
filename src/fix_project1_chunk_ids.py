import json
import pandas as pd

from pathlib import Path
from src.rag_pipeline import retrieve_documents


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = (
    BASE_DIR / "evaluation" / "project1_evaluation_results.csv"
)

df = pd.read_csv(RESULTS_FILE)

print("Recovering retrieved chunk IDs...")

for index, row in df.iterrows():

    existing_ids = json.loads(
        row["retrieved_chunk_ids"]
    )

    if existing_ids:
        continue

    question = row["question"]

    documents = retrieve_documents(question)

    chunk_ids = [
        doc["chunk_id"] for doc in documents
    ]

    df.at[index, "retrieved_chunk_ids"] = json.dumps(
        chunk_ids
    )

    print(question)
    print("Recovered IDs:", len(chunk_ids))

df.to_csv(RESULTS_FILE, index=False)

print("\nRecovery completed!")

print(
    "Questions with missing IDs:",
    sum(
        len(json.loads(ids)) == 0
        for ids in df["retrieved_chunk_ids"]
    )
)