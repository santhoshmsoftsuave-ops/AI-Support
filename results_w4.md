# Week 4 RAG Evaluation — Results

## Overview

Week 4 evaluates the Week 3 retrieval system (vector-only, `TableAwareChunker + BGE-base-en-v1.5`) against a 12-question golden set, identifies retrieval failures, applies exactly one retrieval improvement (BM25 + RRF), and measures the impact.

---

## 1. Golden Set (12 Questions)

All 12 questions were written against the actual corpus **before** running retrieval. Every expected answer is pinned to an exact `chunk_id`.

At least 4 questions contain exact identifiers or tokens directly from the documents (marked ✓ in the Identifier column).

| QID | Question | Expected `chunk_id` | Identifier? | Type |
|-----|----------|---------------------|-------------|------|
| Q01 | What is the resolution for ERR-601 Rate Limit Exceeded in CloudDesk? | `ART-001-table_aware-0007` | ERR-601 ✓ | table |
| Q02 | What SDK error code is thrown when the DataStream publish rate limit of 500 msg/s is exceeded, and what is the recommended action? | `ART-005-table_aware-0019` | DS-3002 ✓ | table |
| Q03 | What information must be included when completing the SF-CL-01 claim form? | `ART-004-table_aware-0019` | SF-CL-01 ✓ | text |
| Q04 | What change did amendment A-2025-02 introduce and what was the monthly pricing impact? | `ART-006-table_aware-0005` | A-2025-02 ✓ | table |
| Q05 | What is the target first response time and update cadence for a P1 Critical support ticket? | `ART-001-table_aware-0012` | P1 ✓ | table |
| Q06 | How many weeks of parental leave does a Manager receive as primary carer? | `ART-003-table_aware-0004` | — | table |
| Q07 | What is the deductible and processing time for a Vehicle Collision claim under SafeGuard Insurance? | `ART-004-table_aware-0003` | — | table |
| Q08 | Which pasta shapes are recommended for Carbonara sauce, and is Carbonara vegetarian? | `ART-002-table_aware-0011` | — | table |
| Q09 | What is CloudDesk's refund policy for new subscriptions? | `ART-001-table_aware-0016` | — | text |
| Q10 | How many days does a party have to remedy a material breach before the contract can be terminated immediately? | `ART-006-table_aware-0016` | — | text |
| Q11 | What is the minimum number of on-site days per week required for an Associate under the hybrid work policy? | `ART-003-table_aware-0009` | — | text |
| Q12 | What form must an employee submit to raise a formal grievance, and what is the submission deadline? | `ART-003-table_aware-0018` | HR-G01 ✓ | text |

Golden set is stored in [`golden_set.jsonl`](golden_set.jsonl).

---

## 2. Baseline — Hit-rate@3

**System:** Vector-only retrieval using `RAGApp` (E5Embedder + ChromaDB cosine, collection `table_aware_row_512_50`).

**Result: 11/12 = 91.7% Hit@3**

| QID | Hit@3 | Rank | Expected chunk |
|-----|-------|------|----------------|
| Q01 | ✓ | 1 | ART-001-table_aware-0007 |
| Q02 | ✓ | 1 | ART-005-table_aware-0019 |
| Q03 | ✓ | 1 | ART-004-table_aware-0019 |
| Q04 | ✗ | — | ART-006-table_aware-0005 |
| Q05 | ✓ | 1 | ART-001-table_aware-0012 |
| Q06 | ✓ | 1 | ART-003-table_aware-0004 |
| Q07 | ✓ | 1 | ART-004-table_aware-0003 |
| Q08 | ✓ | 1 | ART-002-table_aware-0011 |
| Q09 | ✓ | 1 | ART-001-table_aware-0016 |
| Q10 | ✓ | 1 | ART-006-table_aware-0016 |
| Q11 | ✓ | 1 | ART-003-table_aware-0009 |
| Q12 | ✓ | 1 | ART-003-table_aware-0018 |

**Baseline p50 latency: 36.8 ms**

---

## 3. Failure Inspection

### Q04 — Miss

**Question:** What change did amendment A-2025-02 introduce and what was the monthly pricing impact?

**Expected chunk:** `ART-006-table_aware-0005`

Content of expected chunk:
```
| Amendment No. | Effective Date | MSA Section Modified | Nature of Change | Impact on Pricing |
| A-2025-02 | 2025-05-01 | §8.1 (SLA Targets) | Uptime guarantee increased from 99.5% to 99.9% | £5,000/month uplift |
```

**Retrieved chunks (top-3):**
- `ART-006-table_aware-0002` (A-2024-01 amendment row)
- `ART-006-table_aware-0003` (A-2024-02 amendment row)
- `ART-006-table_aware-0004` (A-2025-01 amendment row)

**Root cause:** All six amendment rows share identical structure and vocabulary (Amendment No., Effective Date, MSA Section Modified, Nature of Change, Impact on Pricing). Vector embeddings of these pipe-delimited rows collapse to nearly identical representations. The query contains the exact string "A-2025-02" but that precise identifier has no special weight in a cosine similarity computation — it contributes to the average embedding the same way as surrounding text. The retriever returns the three *most similar in structure* (the first three amendment rows) rather than the one *matching the identifier*.

---

## 4. Failure Classification Tally

| Category | Count | Evidence |
|----------|-------|---------|
| R — Retrieval failure | **1** | Q04: correct chunk `ART-006-table_aware-0005` exists but was not returned in top-3 because six structurally identical amendment rows have near-identical embeddings; exact identifier `A-2025-02` has no keyword-matching weight in vector search |
| G — Generation failure | 0 | — |
| Not-In-Corpus | 0 | — |

**Decision:** 1 retrieval failure driven by exact-identifier disambiguation in a set of structurally identical rows. BM25 keyword matching directly solves this.

---

## 5. Chosen Retrieval Improvement

**One change only: BM25 (top-10) + Vector (top-10) → Reciprocal Rank Fusion → top-3**

### Why BM25 + RRF?

The failure is an exact-identifier miss (`A-2025-02`). The string "A-2025-02" appears verbatim in the target chunk. BM25 assigns an IDF-weighted score to this rare token and ranks `ART-006-table_aware-0005` first when "A-2025-02" appears in the query. Fusing with vector via RRF ensures semantic recall is preserved for all other questions.

### Why not cross-encoder reranking?

Cross-encoder reranking reorders candidates that are already retrieved. For Q04 the expected chunk was not among the top-3 candidates — a reranker cannot fix a miss, only a ranking problem.

### What did NOT change

| Component | Before | After |
|-----------|--------|-------|
| Chunking | `TableAwareChunker(512, 50)` | same |
| Embedding model | `BAAI/bge-base-en-v1.5` | same |
| Vector index | `table_aware_row_512_50` | same |
| LLM | `gpt-4o-mini` via OpenRouter | same |
| **Retrieval** | Vector-only top-3 | **BM25(10) + Vector(10) → RRF → top-3** |

---

## 6. Code Diff — One Retrieval Change

The improvement is implemented as `BM25RRFRetriever` in [`evaluate_w4.py`](evaluate_w4.py). The change is isolated to the retrieval step and uses existing `BM25Retriever` and `rrf_fusion` helpers already present in `rag_app.py`.

**Baseline retriever (vector-only):**
```python
results = app.retrieve(query, top_k=3)  # vector cosine search only
```

**Improved retriever (BM25 + RRF):**
```python
bm25_raw  = self.bm25.search(query, top_k=10)          # keyword search
vec_results = self.index.search(query, self.embedder, top_k=10)  # vector search
fused = rrf_fusion(bm25_raw, vec_results)[:top_k]      # RRF merge → top-3
```

---

## 7. After — Hit-rate@3 and Latency

**System:** BM25 (top-10) + Vector (top-10) → RRF → top-3, same index and embedder.

**Result: 12/12 = 100.0% Hit@3**

| QID | Baseline | Improved | Status |
|-----|----------|----------|--------|
| Q01 | ✓ | ✓ | Hit (both) |
| Q02 | ✓ | ✓ | Hit (both) |
| Q03 | ✓ | ✓ | Hit (both) |
| Q04 | ✗ | ✓ | **Fixed** |
| Q05 | ✓ | ✓ | Hit (both) |
| Q06 | ✓ | ✓ | Hit (both) |
| Q07 | ✓ | ✓ | Hit (both) |
| Q08 | ✓ | ✓ | Hit (both) |
| Q09 | ✓ | ✓ | Hit (both) |
| Q10 | ✓ | ✓ | Hit (both) |
| Q11 | ✓ | ✓ | Hit (both) |
| Q12 | ✓ | ✓ | Hit (both) |

**After p50 latency: 37.1 ms**

---

## 8. Before / After Summary

| Metric | Before | After | Delta |
|--------|--------|-------|-------|
| Hit@3 | 11/12 (91.7%) | 12/12 (100.0%) | **+8.3%** |
| p50 latency | 36.8 ms | 37.1 ms | +0.3 ms |
| Failures fixed | — | Q04 | 1/1 (100%) |

---

## 9. Per-Question Fixed / Unfixed Analysis

| QID | Type | Identifier | Baseline | Improved | Outcome |
|-----|------|-----------|----------|----------|---------|
| Q04 (only miss) | R | A-2025-02 ✓ | ✗ | ✓ | **Fixed** — BM25 matched exact amendment identifier |

All other failures: none. The single retrieval failure was the exact-identifier disambiguation problem, and BM25 resolved it completely.

---

## 10. Shipping Decision

**SHIP ✓**

| Criterion | Value | Assessment |
|-----------|-------|-----------|
| Hit@3 improvement | 91.7% → 100.0% (+8.3%) | Significant — eliminated all failures |
| p50 latency change | 36.8 ms → 37.1 ms (+0.3 ms) | Negligible — < 1% overhead |
| Failures fixed | 1/1 | Complete fix |
| Regressions | 0 | None introduced |

The BM25 + RRF improvement eliminates the only retrieval failure with essentially zero latency cost. The BM25 index is built in-memory at startup (~0.1 s) and adds a parallel keyword search alongside the existing vector search, then fuses with RRF. No chunking, embedding, or LLM changes are required. The improvement is worth shipping.
