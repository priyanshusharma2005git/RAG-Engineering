# Project 1: Semantic Caching and Heuristic Model Routing

## 1. Overview

Project 1 improves the baseline Retrieval-Augmented Generation (RAG) system through two techniques:

1. **Semantic Caching:** Reuses previously generated answers for semantically similar questions to reduce unnecessary retrieval and LLM generation.
2. **Heuristic Model Routing:** Selects an LLM based on question complexity using predefined keywords and question characteristics.

The objective is to improve response efficiency while maintaining answer quality.

## 2. Technology Stack

- Python
- FastAPI
- ChromaDB
- Sentence Transformers
- Ollama
- Pandas
- Scikit-learn

### Models

**Embedding Model:**
- sentence-transformers/all-MiniLM-L6-v2

**LLM Models:**
- llama3.2:3b
- qwen2.5:1.5b

## 3. Semantic Caching Implementation

A separate ChromaDB collection named `semantic_cache` stores:

- Original questions
- Generated answers
- Source information
- Creation timestamps
- Question embeddings

When a new question arrives:

1. Generate its embedding.
2. Search the semantic cache.
3. Calculate similarity with the closest cached question.
4. If similarity is at least 0.90, return the cached answer.
5. Otherwise, continue with retrieval and answer generation.
6. Save the newly generated answer in the cache.

### Cache Evaluation

| Metric | Result |
|---|---:|
| Total test questions | 10 |
| Cache hits | 10 |
| Cache hit rate | 100% |
| Average cache lookup latency | 34.86 ms |

The warm-cache evaluation achieved a 100% hit rate on the ten previously evaluated questions.

## 4. Heuristic Model Routing

A rule-based routing mechanism selects between two local language models.

The router considers:

- Complex keywords
- Question length
- Presence of conjunctions such as "and"

### Routing Configuration

| Route | Model |
|---|---|
| Simple | llama3.2:3b |
| Complex | qwen2.5:1.5b |

### Router Evaluation

The router was evaluated using ten manually labeled questions.

| Metric | Score |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1-score | 100% |

**Important:** These results represent a small, manually selected test set. They do not establish generalization to unseen questions.

## 5. Performance Evaluation

The baseline and Project 1 implementations were evaluated using the same ten questions.

### Baseline vs Project 1

| Metric | Baseline RAG | Project 1 |
|---|---:|---:|
| Average retrieval latency | 228.88 ms | 72.42 ms |
| Average generation latency | 131.53 sec | 147.61 sec |
| Average total latency | 131.76 sec | 148.18 sec |
| P95 total latency | 158.90 sec | 318.20 sec |

### Performance Observations

- Average retrieval latency decreased from 228.88 ms to 72.42 ms.
- Average generation latency increased from 131.53 seconds to 147.61 seconds.
- Average cold-cache total latency increased by approximately 12.46%.
- P95 latency also increased.

Therefore, Project 1 did not improve cold-cache end-to-end latency.

### Warm Cache Performance

The warm-cache test produced:

| Metric | Result |
|---|---:|
| Cache hits | 10/10 |
| Cache hit rate | 100% |
| Average cache lookup latency | 34.86 ms |

Compared with the baseline average total latency of approximately 131.76 seconds, the warm-cache lookup was approximately 99.97% faster.

This demonstrates the potential benefit of semantic caching when previously encountered questions are asked again or sufficiently similar questions arrive.

## 6. Answer Quality Evaluation

Answer quality was evaluated using an LLM-as-a-Judge approach.

The evaluator assessed three dimensions:

1. **Faithfulness:** Whether factual claims were supported by retrieved context.
2. **Answer Relevance:** Whether the answer addressed the user's question.
3. **Context Relevance:** Whether the retrieved documents contained useful information.

Each metric was scored on a scale of 1 to 5.

### Baseline vs Project 1

| Metric | Baseline | Project 1 |
|---|---:|---:|
| Faithfulness | 3.90/5 | 4.00/5 |
| Answer Relevance | 5.00/5 | 5.00/5 |
| Context Relevance | 4.10/5 | 4.00/5 |
| Successful Evaluations | 10/10 | 10/10 |

### Quality Observations

- Faithfulness improved slightly.
- Answer relevance remained unchanged.
- Context relevance decreased slightly.
- Overall answer quality remained broadly consistent.

The evaluation used the saved retrieved chunk IDs to evaluate Project 1 answers against their corresponding stored context.

## 7. Project 1 Architecture

The request processing workflow:

1. User submits a question.
2. Semantic cache checks for a similar question.
3. If a cache hit occurs, the cached answer and sources are returned.
4. If a cache miss occurs, the heuristic router selects a model.
5. ChromaDB retrieves relevant document chunks.
6. The selected Ollama model generates an answer.
7. The answer and source information are stored in the semantic cache.
8. Request metrics are logged.

## 8. Key Findings

- Semantic caching successfully reused answers for all ten warm-cache test questions.
- Warm-cache lookup latency averaged 34.86 ms.
- Retrieval latency decreased compared with baseline.
- Cold-cache generation and total latency increased.
- Answer quality remained broadly stable.
- Heuristic routing achieved 100% accuracy on the small manually labeled test set.

## 9. Limitations

1. Evaluation was performed using only ten questions.
2. Router performance needs validation on a larger, unseen dataset.
3. The semantic similarity threshold of 0.90 requires further experimentation.
4. Cold-cache latency did not improve.
5. Local Ollama inference does not provide a direct per-request API cost measurement.
6. LLM-as-a-Judge scores should be supplemented with human evaluation.

## 10. Future Improvements

- Experiment with different semantic similarity thresholds.
- Improve model selection using measured latency and answer quality.
- Expand the evaluation dataset.
- Introduce tenant-aware semantic caching.
- Add cache expiration and invalidation mechanisms.
- Optimize LLM inference latency.
- Evaluate retrieval and generation quality on larger datasets.

## 11. Conclusion

Project 1 successfully implemented semantic caching and heuristic model routing in the baseline RAG system.

The most significant result was the warm-cache performance, achieving a 100% cache hit rate and an average lookup latency of 34.86 ms across ten previously evaluated questions.

Although cold-cache end-to-end latency increased, answer quality remained broadly consistent with the baseline.

This project establishes a foundation for further RAG engineering improvements, particularly multi-tenant retrieval and more advanced retrieval strategies.