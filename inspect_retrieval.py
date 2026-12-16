from src.rag_pipeline import retrieve_documents

question = "How do I define a function in Python?"

documents = retrieve_documents(
    question,
    top_k=5
)

print("\nTOTAL RETRIEVED DOCUMENTS:", len(documents))

for index, document in enumerate(documents, start=1):

    print("\n" + "=" * 60)
    print("DOCUMENT:", index)

    print("CHUNK ID:", document["chunk_id"])
    print("DOCUMENT ID:", document["doc_id"])
    print("TITLE:", document["title"])
    print("CATEGORY:", document["category"])
    print("DISTANCE:", document["distance"])

    print("\nCONTENT:")
    print(document["text"][:1500])