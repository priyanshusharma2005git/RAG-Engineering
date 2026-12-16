from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import requests

from src.rag_pipeline import ask_question, collection


# -----------------------------------
# FASTAPI APPLICATION
# -----------------------------------

app = FastAPI(
    title="RAG Engineering API",
    description="Technical Documentation RAG System",
    version="1.0.0"
)


# -----------------------------------
# REQUEST MODEL
# -----------------------------------

class QuestionRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to ask the RAG system"
    )


# -----------------------------------
# RESPONSE MODELS
# -----------------------------------

class Source(BaseModel):

    source_number: int
    title: str
    category: str
    source: str
    distance: float


class QuestionResponse(BaseModel):

    question: str
    answer: str
    sources: List[Source]


# -----------------------------------
# ROOT ENDPOINT
# -----------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to RAG Engineering API",
        "status": "running",
        "documentation": "/docs"
    }


# -----------------------------------
# HEALTH CHECK
# -----------------------------------

@app.get("/health")
def health_check():

    # Check ChromaDB
    try:

        total_chunks = collection.count()

        vector_status = "connected"

    except Exception:

        total_chunks = 0

        vector_status = "disconnected"


    # Check Ollama
    try:

        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=5
        )

        response.raise_for_status()

        ollama_status = "connected"

    except requests.exceptions.RequestException:

        ollama_status = "disconnected"


    # Overall health
    healthy = (
        vector_status == "connected"
        and ollama_status == "connected"
        and total_chunks > 0
    )

    return {
        "status": "healthy" if healthy else "degraded",
        "vector_database": vector_status,
        "ollama": ollama_status,
        "total_chunks": total_chunks
    }


# -----------------------------------
# ASK ENDPOINT
# -----------------------------------

@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask(request: QuestionRequest):

    print("\nFASTAPI REQUEST RECEIVED")

    try:

        result = ask_question(request.question)

        print("RAG PIPELINE EXECUTION COMPLETED")

        return result

    except requests.exceptions.RequestException:

        raise HTTPException(
            status_code=503,
            detail="LLM service is currently unavailable."
        )

    except Exception:

        import logging

        logging.exception("RAG pipeline failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question."
        )