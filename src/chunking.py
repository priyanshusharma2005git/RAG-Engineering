import json
import csv
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "corpus"
OUTPUT_FILE = CORPUS_DIR / "chunks.jsonl"
METADATA_FILE = CORPUS_DIR / "metadata.csv"


# Chunk configuration
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 400


def load_metadata():

    metadata = {}

    if not METADATA_FILE.exists():
        print("metadata.csv not found!")
        return metadata

    with open(METADATA_FILE, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:
            metadata[row["doc_id"]] = row

    return metadata


def load_documents():

    documents = []

    metadata = load_metadata()

    for file_path in CORPUS_DIR.rglob("*.txt"):

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            continue

        doc_id = file_path.name

        doc_metadata = metadata.get(doc_id, {})

        title = doc_metadata.get("title", doc_id)
        category = doc_metadata.get("category", file_path.parent.name)
        source = doc_metadata.get("source", "")

        # Remove the Title and Source header lines
        lines = content.splitlines()

        content_start = 0

        for index, line in enumerate(lines):
            if line.startswith("Source:"):
                content_start = index + 1
                break

        content = "\n".join(lines[content_start:]).strip()

        documents.append({
            "doc_id": doc_id,
            "title": title,
            "category": category,
            "source": source,
            "content": content
        })

    return documents


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for document in documents:

        chunks = splitter.split_text(document["content"])

        for index, chunk in enumerate(chunks):

            chunk_data = {
                "chunk_id": f'{document["doc_id"]}_{index}',
                "doc_id": document["doc_id"],
                "title": document["title"],
                "category": document["category"],
                "source": document["source"],
                "text": chunk
            }

            all_chunks.append(chunk_data)

    return all_chunks


def save_chunks(chunks):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():

    print("\nLoading documents...")

    documents = load_documents()

    print(f"Documents loaded: {len(documents)}")

    print("\nSplitting documents into chunks...")

    chunks = chunk_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    print("\nSaving chunks...")

    save_chunks(chunks)

    print(f"Chunks saved to: {OUTPUT_FILE}")

    print("\nChunking completed successfully!")


if __name__ == "__main__":
    main()