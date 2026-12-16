import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

files = {
    "Retrieval and Generation": BASE_DIR / "evaluation" / "evaluation_results.csv",
    "Answer Quality": BASE_DIR / "evaluation" / "answer_quality_results.csv"
}

for name, file_path in files.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nNumber of records:", len(df))

    print("\nFirst two records:")
    print(df.head(2).to_string(index=False))

    print("\nMissing values:")
    print(df.isnull().sum())

    # ----------------------------------
# FINAL BASELINE METRICS
# ----------------------------------

retrieval_df = pd.read_csv(
    BASE_DIR / "evaluation" / "evaluation_results.csv"
)

quality_df = pd.read_csv(
    BASE_DIR / "evaluation" / "answer_quality_results.csv"
)

print("\n" + "=" * 60)
print("FINAL BASELINE METRICS")
print("=" * 60)

print("\nRETRIEVAL PERFORMANCE")

print(
    "Successful retrievals:",
    (retrieval_df["retrieval_status"] == "success").sum(),
    "/",
    len(retrieval_df)
)

print(
    "Average MRR:",
    round(retrieval_df["reciprocal_rank"].mean(), 4)
)

print(
    "Average Precision@5:",
    round(retrieval_df["precision_at_5"].mean() * 100, 2),
    "%"
)

print(
    "Average Recall@5:",
    round(retrieval_df["recall_at_5"].mean() * 100, 2),
    "%"
)

print("\nGENERATION PERFORMANCE")

print(
    "Successful generations:",
    (retrieval_df["generation_status"] == "success").sum(),
    "/",
    len(retrieval_df)
)

print(
    "Average retrieval latency:",
    round(retrieval_df["retrieval_latency_ms"].mean(), 2),
    "ms"
)

print(
    "Average generation latency:",
    round(retrieval_df["generation_latency_ms"].mean() / 1000, 2),
    "seconds"
)

print(
    "Average total latency:",
    round(retrieval_df["total_latency_ms"].mean() / 1000, 2),
    "seconds"
)

print("\nANSWER QUALITY")

for metric in [
    "faithfulness",
    "answer_relevance",
    "context_relevance"
]:

    print(
        metric,
        ":",
        round(quality_df[metric].mean(), 2),
        "/5"
    )