# Baseline RAG System — Evaluation Report

## 1. Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system that answers questions using technical documentation.

The system retrieves relevant document chunks from a vector database and uses a locally hosted Large Language Model (LLM) to generate answers based on the retrieved context.

## 2. Technology Stack

- Python
- FastAPI
- ChromaDB
- Sentence Transformers
- `sentence-transformers/all-MiniLM-L6-v2`
- Ollama
- Llama 3.2 (3B)
- SQLite
- Pandas

## 3. Dataset and Retrieval Configuration

| Setting | Value |
|---|---|
| Indexed document chunks | 1,709 |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Retrieval strategy | Semantic similarity search |
| Top-K | 5 chunks |
| Evaluation questions | 10 |

## 4. Retrieval Evaluation

The retrieval system was evaluated using 10 questions and manually curated relevance judgments.

| Metric | Result |
|---|---:|
| Successful retrievals | 10/10 |
| Category Retrieval Hit Rate | 100% |
| Mean Reciprocal Rank (MRR) | 1.00 |
| Precision@5 | 36.00% |
| Recall@5 | 60.28% |

**Interpretation:** MRR of 1.00 means that, according to the current relevance judgments, the first relevant retrieved chunk appeared at rank 1 for each question. Precision@5 and Recall@5 show that there is still room to improve the relevance and coverage of the five retrieved chunks.

## 5. Generation and Latency Evaluation

| Metric | Average |
|---|---:|
| Successful generations | 10/10 |
| Retrieval latency | 228.88 ms |
| Generation latency | 131.53 seconds |
| Total latency | 131.76 seconds |

Generation is the main latency bottleneck in this baseline. The system uses a locally hosted LLM, and these measurements reflect the current local setup.

## 6. Answer Quality Evaluation

An LLM-as-a-Judge evaluation was used to score generated answers on three dimensions.

| Metric | Average score |
|---|---:|
| Faithfulness | 3.90/5 |
| Answer relevance | 5.00/5 |
| Context relevance | 4.10/5 |

- **Faithfulness:** Whether the generated answer is supported by the retrieved context.
- **Answer relevance:** Whether the answer addresses the user's question.
- **Context relevance:** Whether the retrieved context is useful for answering the question.

These judge scores are estimates, not ground truth. They should be interpreted cautiously and ideally spot-checked by a human.

## 7. Observations

- Retrieval and generation completed successfully for all 10 evaluation questions.
- The category-based retrieval hit rate was 100%.
- MRR was 1.00 against the manually curated relevance judgments.
- Answer relevance scored 5.00/5 on average.
- Faithfulness scored 3.90/5, indicating opportunities to reduce claims that are not fully supported by retrieved context.
- Context relevance scored 4.10/5.
- Generation latency was substantially higher than retrieval latency.

## 8. Current Limitations

1. The evaluation set contains only 10 questions, so results may not generalize to a larger range of queries.
2. Relevance judgments are manually curated and may not cover every relevant chunk in the corpus. Recall@5 is measured against those judgments.
3. Some retrieved chunks may be only partially relevant.
4. Generated answers may contain unsupported statements.
5. LLM-as-a-Judge scores can be imperfect and require human spot-checking.
6. Local LLM generation is the primary performance bottleneck in the measured setup.

## 9. Conclusion

The baseline RAG system demonstrates document ingestion, chunking, embedding generation, vector storage, semantic retrieval, context construction, local LLM answer generation, API integration, request monitoring, and evaluation.

The metrics in this report establish an initial benchmark for comparing future improvements to retrieval quality, answer faithfulness, and response latency.

## 10. Benchmark Summary

| Area | Metric | Baseline |
|---|---|---:|
| Retrieval | Successful retrievals | 10/10 |
| Retrieval | Category Retrieval Hit Rate | 100% |
| Retrieval | MRR | 1.00 |
| Retrieval | Precision@5 | 36.00% |
| Retrieval | Recall@5 | 60.28% |
| Performance | Average retrieval latency | 228.88 ms |
| Performance | Average generation latency | 131.53 sec |
| Performance | Average total latency | 131.76 sec |
| Answer quality | Faithfulness | 3.90/5 |
| Answer quality | Answer relevance | 5.00/5 |
| Answer quality | Context relevance | 4.10/5 |
