# RAG Engineering

An end-to-end Retrieval-Augmented Generation (RAG) system built with
Python, FastAPI, ChromaDB, Sentence Transformers, and Ollama.

The application retrieves relevant information from technical
documentation and generates context-aware answers using a locally hosted
Large Language Model (LLM).

## Overview

This project demonstrates a complete baseline RAG workflow:

1.  Collect and process technical documentation.
2.  Split documents into smaller, overlapping chunks.
3.  Generate vector embeddings for each chunk.
4.  Store embeddings and metadata in ChromaDB.
5.  Retrieve the top five relevant chunks for a user question.
6.  Construct a context-aware prompt.
7.  Generate an answer using Ollama and Llama 3.2 (3B).
8.  Serve the system through a FastAPI REST API.
9.  Monitor requests and evaluate retrieval, performance, and answer
    quality.

The project uses a locally hosted LLM rather than a paid cloud LLM API.

## Architecture

``` text
Technical Documentation
          |
          v
   Document Processing
          |
          v
      Text Chunking
          |
          v
   Embedding Generation
          |
          v
       ChromaDB
      Vector Store


       User Question
             |
             v
          FastAPI
             |
             v
     Semantic Retrieval
             |
             v
     Retrieve Top 5 Chunks
             |
             v
     Context Construction
             |
             v
       Ollama / Llama 3.2
             |
             v
       Generated Answer
             |
             v
       JSON API Response
```

## Technology Stack

  Technology              Purpose
  ----------------------- --------------------------------
  Python                  Core programming language
  FastAPI                 REST API development
  ChromaDB                Vector database
  Sentence Transformers   Text embedding generation
  `all-MiniLM-L6-v2`      Embedding model
  Ollama                  Local LLM runtime
  Llama 3.2 (3B)          Answer generation
  SQLite                  Request monitoring
  Pandas                  Evaluation and result analysis

## Key Features

### Document ingestion and chunking

-   Processes technical documentation from multiple sources.
-   Splits documents into overlapping text chunks.
-   Uses a recursive character-based text-splitting strategy.
-   Configured chunk size: 2,000 characters.
-   Configured chunk overlap: 400 characters.

### Embedding generation and vector storage

-   Generates embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
-   Stores vectors, document text, and metadata in ChromaDB.
-   Supports semantic similarity search.

### Retrieval and answer generation

-   Retrieves the top five chunks for each question.
-   Builds a context from retrieved documentation.
-   Uses Ollama to run Llama 3.2 (3B) locally.
-   Returns an answer with source information.

### FastAPI application

-   Exposes the RAG pipeline through a REST API.
-   Validates incoming questions.
-   Returns structured JSON responses.
-   Provides interactive API documentation through Swagger UI.

### Request monitoring

-   Uses SQLite to store request-level metrics.
-   Tracks retrieval, generation, and total latency.
-   Records model, route, cache status, token counts, estimated cost,
    and request status where available.

### Evaluation

-   Uses manually created questions and relevance judgments.
-   Measures retrieval performance with MRR, Precision@5, and Recall@5.
-   Measures retrieval and generation latency.
-   Evaluates faithfulness, answer relevance, and context relevance
    using an LLM-as-a-Judge approach.

## Baseline Evaluation Results

The baseline system was evaluated using 10 questions. The results below
are the current measured baseline.

### Retrieval Performance

  Metric                         Result
  ---------------------------- --------
  Successful retrievals           10/10
  Mean Reciprocal Rank (MRR)       1.00
  Precision@5                    36.00%
  Recall@5                       60.28%

### Generation Performance

  Metric                                 Result
  ---------------------------- ----------------
  Successful generations                  10/10
  Average retrieval latency           228.88 ms
  Average generation latency     131.53 seconds
  Average total latency          131.76 seconds

### Answer Quality

  Metric                Average score
  ------------------- ---------------
  Faithfulness                 3.90/5
  Answer relevance             5.00/5
  Context relevance            4.10/5

**Evaluation note:** These are initial benchmark results from a
10-question dataset. Relevance judgments are manually curated, and
answer-quality scores are produced by an LLM-as-a-Judge evaluator. The
scores are approximate and should be supplemented with human review and
a larger test set.

For more details, see
[`evaluation/baseline_evaluation_report.md`](evaluation/baseline_evaluation_report.md).

## Project Structure

``` text
RAG-Engineering/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── rag_pipeline.py
│   ├── chunking.py
│   ├── embed_store.py
│   ├── evaluate.py
│   ├── answer_quality_evaluate.py
│   └── monitoring/
│       ├── __init__.py
│       └── request_logger.py
├── corpus/
│   └── README.md
├── evaluation/
│   ├── questions.json
│   ├── relevance_judgments.json
│   ├── evaluation_results.csv
│   ├── answer_quality_results.csv
│   └── baseline_evaluation_report.md
├── inspect_results.py
├── inspect_retrieval.py
└── inspect_relevant_chunks.py
```

This is an illustrative structure. Keep the filenames and folders in
this README aligned with the files actually present in your repository.

## Installation and Setup

### 1. Clone the repository

Replace `YOUR_USERNAME` with your GitHub username.

``` bash
git clone https://github.com/YOUR_USERNAME/RAG-Engineering.git
cd RAG-Engineering
```

### 2. Create and activate a virtual environment

On Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama from its official website: https://ollama.com/

Pull the model:

``` bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running before sending requests to the
application.

### 5. Build the vector database

First, make sure the corpus files are available locally. Then run the
project's document chunking and embedding/storage scripts.

The commands below are examples; use them if they match the entry points
implemented in your scripts:

``` bash
python -m src.chunking
python -m src.embed_store
```

These steps create or populate the local ChromaDB collection used by the
RAG pipeline. The vector database is not included in the repository and
must be generated locally.

### 6. Start the API

``` bash
uvicorn app:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

## Running Evaluation

Run the full retrieval and generation evaluation:

``` bash
python -m src.evaluate
```

Run retrieval-only evaluation:

``` bash
python -m src.evaluate --retrieval-only
```

Run answer-quality evaluation:

``` bash
python -m src.answer_quality_evaluate
```

Evaluation outputs are saved in the `evaluation/` directory.
Answer-quality evaluation uses the configured local Ollama model and may
take time to complete.

## Current Limitations

-   The initial evaluation dataset contains only 10 questions.
-   Some retrieved chunks are only partially relevant.
-   Generated answers may include claims that are not fully supported by
    retrieved context.
-   Local LLM generation is the main latency bottleneck in the current
    benchmark.
-   LLM-as-a-Judge scores are approximate and require human
    spot-checking.
-   The vector database must be rebuilt locally after cloning if it is
    not distributed with the repository.

## Future Improvements

Planned extensions include:

-   Semantic caching to reuse answers for similar questions.
-   Cost-aware model routing.
-   Permission-aware multi-tenant retrieval.
-   Graph-based retrieval for multi-hop questions.
-   Improved retrieval precision and recall.
-   Reduced generation latency.
-   A larger and more diverse evaluation dataset.

## Learning Outcomes

This project has provided practical experience with:

-   Retrieval-Augmented Generation architecture.
-   Document ingestion and text chunking.
-   Text embeddings and semantic search.
-   Vector database integration.
-   Local LLM inference with Ollama.
-   REST API development with FastAPI.
-   Request monitoring and latency measurement.
-   Retrieval evaluation and answer-quality assessment.
-   Benchmarking and identifying system bottlenecks.

## Author

**Priyanshu**\
Computer Science \| Machine Learning \| Deep Learning \| AI Engineering

------------------------------------------------------------------------

This project is being developed incrementally, starting with a measured
baseline RAG implementation and progressing toward more advanced RAG
engineering techniques.





## Project 1: Semantic Caching & Heuristic Model Routing

### Overview

Enhanced the baseline RAG pipeline with semantic caching and heuristic model routing to improve response efficiency while maintaining answer quality.

### Key Features

**1. Semantic Caching**
- Implemented semantic similarity-based caching using ChromaDB.
- Reuses previously generated answers for similar questions.
- Uses `all-MiniLM-L6-v2` to generate question embeddings.
- Configured a similarity threshold of 0.90.
- Stores answers and their source information.

**2. Heuristic Model Routing**
- Implemented rule-based question complexity detection.
- Routes questions to different Ollama models.
- Uses question keywords, length, and structure to determine complexity.

| Route | Model |
|---|---|
| Simple | llama3.2:3b |
| Complex | qwen2.5:1.5b |

**3. Performance Monitoring**
- Tracks retrieval latency.
- Tracks generation latency.
- Measures total request latency.
- Records cache hits and misses.
- Evaluates routing performance.

### Evaluation Results

Evaluated using 10 manually selected questions.

#### Performance Comparison

| Metric | Baseline | Project 1 |
|---|---:|---:|
| Retrieval Latency | 228.88 ms | 72.42 ms |
| Generation Latency | 131.53 sec | 147.61 sec |
| Total Latency | 131.76 sec | 148.18 sec |

#### Semantic Cache Performance

| Metric | Result |
|---|---:|
| Cache Hit Rate | 100% |
| Average Cache Lookup | 34.86 ms |
| Warm Cache Questions | 10/10 |

Warm-cache lookup latency was approximately 99.97% lower than baseline average total latency.

#### Answer Quality Comparison

| Metric | Baseline | Project 1 |
|---|---:|---:|
| Faithfulness | 3.90/5 | 4.00/5 |
| Answer Relevance | 5.00/5 | 5.00/5 |
| Context Relevance | 4.10/5 | 4.00/5 |

#### Router Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1-score | 100% |

Note: Router evaluation used a small, manually labeled dataset of 10 questions. These results should not be interpreted as generalization performance.

### Key Findings

- Reduced average retrieval latency.
- Achieved 100% cache hits on the warm-cache test set.
- Maintained broadly consistent answer quality.
- Cold-cache total latency increased by approximately 12.46%.
- Demonstrated the potential of semantic caching for repeated and similar queries.

### Limitations

- Small evaluation dataset.
- Cold-cache latency requires further optimization.
- Heuristic routing needs testing on a larger dataset.
- Similarity threshold requires further tuning.
- Actual API cost savings were not measured because inference uses local Ollama models.