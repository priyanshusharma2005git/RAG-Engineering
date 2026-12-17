import pandas as pd
from pathlib import Path


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.router import route_question


# -----------------------------------
# TEST DATASET
# -----------------------------------

test_data = [

    ("What is Python?", "simple"),

    ("How do I define a function in Python?", "simple"),

    ("How do I create a POST endpoint in FastAPI?", "simple"),

    ("What is supervised learning?", "simple"),

    ("How does Python handle exceptions?", "simple"),

    ("What is database indexing?", "simple"),

    ("How does a neural network learn?", "complex"),

    ("Compare supervised and unsupervised learning.", "complex"),

    ("Explain the architectural differences between monolithic applications and microservices.", "complex"),

    ("How can I deploy a FastAPI application using Docker?", "complex")

]


# -----------------------------------
# PREDICTIONS
# -----------------------------------

y_true = []
y_pred = []

for question, actual_route in test_data:

    result = route_question(question)

    predicted_route = result["route"]

    y_true.append(actual_route)
    y_pred.append(predicted_route)


# -----------------------------------
# METRICS
# -----------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    pos_label="complex"
)

recall = recall_score(
    y_true,
    y_pred,
    pos_label="complex"
)

f1 = f1_score(
    y_true,
    y_pred,
    pos_label="complex"
)


# -----------------------------------
# DISPLAY RESULTS
# -----------------------------------

print("\nROUTER EVALUATION RESULTS")
print("=" * 50)

print(f"Accuracy:  {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall:    {recall:.2f}")
print(f"F1 Score:  {f1:.2f}")


print("\nCLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        y_true,
        y_pred,
        labels=["simple", "complex"],
        zero_division=0
    )
)


print("\nCONFUSION MATRIX")
print("=" * 50)

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=["simple", "complex"]
    )
)


# -----------------------------------
# SAVE ROUTER RESULTS
# -----------------------------------

results = []

for index, (question, actual_route) in enumerate(test_data):

    predicted_route = y_pred[index]

    results.append({
        "question": question,
        "actual_route": actual_route,
        "predicted_route": predicted_route,
        "correct": actual_route == predicted_route
    })


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR
    / "evaluation"
    / "router_evaluation_results.csv"
)

pd.DataFrame(results).to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nRouter evaluation results saved!")
print(OUTPUT_FILE)