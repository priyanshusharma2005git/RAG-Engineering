import json
from pathlib import Path

CHUNKS_FILE = Path("corpus/chunks.jsonl")

question = "How can I deploy a FastAPI application using Docker?"

keywords = [
    "Dockerfile",
    "docker build",
    "docker run",
    "container image",
    "Docker container",
    "deploy using Docker",
    "FastAPI in Containers",
    "docker compose",
    "build and deploy",
    "container deployment"
]

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

    for line in file:

        if not line.strip():
            continue

        chunk = json.loads(line)

        text = chunk["text"].lower()

        if chunk["category"] != "fastapi":
            continue

        if any(keyword in text for keyword in keywords):

            print("\n" + "=" * 60)

            print("CHUNK ID:", chunk["chunk_id"])
            print("DOCUMENT ID:", chunk["doc_id"])
            print("TITLE:", chunk["title"])
            print("CATEGORY:", chunk["category"])

            print("\nCONTENT:")
            print(chunk["text"][:1500])