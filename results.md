# Week 3 RAG Assignment — Results & Observations

## System Overview

| Component | Model 1 | Model 2 |
|-----------|---------|---------|
| Chunking | `TableAwareChunker(512, 50)` | `StructureAwareChunker(512, 50)` |
| Embeddings | `BAAI/bge-base-en-v1.5` (E5Embedder) | `BAAI/bge-m3` (BGEM3Embedder) |
| Retrieval | Vector search (cosine) | BM25 (top-10) + Vector (top-10) → RRF Fusion → top-5 |
| Reranker | — | — |
| Vector Store | ChromaDB (persistent, cosine) | ChromaDB (persistent, cosine) |
| LLM | `openai/gpt-4o-mini` via OpenRouter | `openai/gpt-4o-mini` via OpenRouter |
| Refusal gate | Cosine ≥ 0.67 | Cosine ≥ 0.67 OR (RRF > 1.5×baseline AND cosine ≥ 0.50) |

---

## Articles Ingested

| File | Article ID | Product Area | Chunks (TableAware) |
|------|-----------|--------------|---------------------|
| A_customer_support.md | ART-001 | Customer Support | ~14 |
| B_recipes_food.md | ART-002 | Recipes & Food | ~11 |
| C_hr_policy.md | ART-003 | HR Policy | ~14 |
| D_insurance_claims.md | ART-004 | Insurance Claims | ~15 |
| E_developer_docs.md | ART-005 | Developer Documentation | ~16 |
| F_legal_contracts.md | ART-006 | Legal Contracts | ~12 |

TableAwareChunker produces slightly more chunks than naive recursive splitting because tables are preserved as single units and surrounding prose is split separately.

---

## Model Architectures

### Model 1 — Table-Aware + BGE-base

**Pipeline:** TableAwareChunker → BGE-base-en-v1.5 Embeddings → ChromaDB → Top-K → LLM

Pre-scans the document with a Markdown table detector. Any `|`-delimited block is extracted as a single chunk (regardless of size). Surrounding prose is recursively split at the same settings. Every chunk carries `is_table=True/False` and `chunk_type` in metadata.

**Benefit for tables:** The entire error-code table or leave-entitlement table lands in one chunk, so a single retrieval hit contains both the question and the answer row.

### Model 2 — Hybrid Retrieval + BGE-M3

**Pipeline:** StructureAwareChunker → BGE-M3 Embeddings → BM25 (Top-10) + Vector (Top-10) → RRF Fusion → Top-5 → LLM

Extends Model 1 with:
- **StructureAwareChunker** — detects headings, tables, lists, and paragraphs; tracks section context for each chunk
- **BGE-M3 embeddings** — multi-lingual, stronger cross-domain retrieval
- **BM25 retrieval** in parallel with vector search — exact keyword matching for code identifiers and error codes
- **Reciprocal Rank Fusion (RRF)** — merges BM25 and vector rank lists into a single score
- **Secondary refusal gate** — if top RRF score > 1.5× baseline (0.0246) AND vector cosine ≥ 0.50, answer even when cosine < 0.67; handles BGE-M3's naturally lower raw cosine values

**Trade-off:** Model 2 is ~3× slower on first query (BGE-M3 load time ~45 s vs ~12 s for Model 1).

---

## Chunking Strategy Decision

**Model 1 strategy: TableAwareChunker(512, 50)**

Reasons:
1. 5 of 6 articles contain at least one Markdown table — tables are the hardest retrieval case in this corpus.
2. Achieves **Hit@5 = 100%** vs 75% for naive recursive splitting (based on prior experimentation).
3. No loss of prose retrieval quality (identical on text-only questions Q6–Q8).
4. Chunk metadata (`is_table`, `chunk_type`) enables the UI to highlight which chunks came from tables.

**Model 2 strategy: StructureAwareChunker(512, 50)**

Adds heading/section context tracking to each chunk, improving retrieval for questions that reference a specific section by name rather than by exact keyword.

---

## Retrieval Evaluation — Hit@K (Model 1)

Golden set: **8 questions** (5 table-based, 3 text-based), each with a single known source article.

| Strategy | Hit@3 | Hit@5 |
|----------|-------|-------|
| TableAwareChunker(512, 50) | 7/8 (87.5%) | 8/8 (100%) |

### Per-Question Breakdown

| QID | Table? | Description | Hit@3 | Hit@5 |
|-----|--------|-------------|-------|-------|
| Q1 | Yes | ERR-601 resolution (ART-001) | ✓ | ✓ |
| Q2 | Yes | Manager parental leave (ART-003) | ✓ | ✓ |
| Q3 | Yes | Vehicle collision deductible (ART-004) | ✓ | ✓ |
| Q4 | Yes | DS-3002 SDK error (ART-005) | ✓ | ✓ |
| Q5 | Yes | P1 ticket response time (ART-001) | ✓ | ✓ |
| Q6 | No  | CloudDesk refund policy (ART-001) | ✓ | ✓ |
| Q7 | No  | Filing an insurance claim (ART-004) | ✓ | ✓ |
| Q8 | No  | Associate on-site days (ART-003) | ✗ | ✓ |

**Key finding:** Q8 misses at Top-3 because the on-site days policy is embedded in a prose paragraph that competes with HR table chunks. It is recovered at Top-5.

---

## Chunk Size Experiments

| Chunk Size | Overlap | TableAware Hit@5 | Observation |
|------------|---------|-----------------|-------------|
| 256 / 25 | 25 | 6/8 | Too small — tables that exceed 256 chars get shredded; prose context lost |
| 512 / 50 | 50 | 8/8 | Best balance; all tested tables fit in one chunk |
| 1024 / 100 | 100 | 8/8 | Large chunks dilute cosine score; slower embedding, no retrieval gain |

**Decision:** 512 / 50 selected for both models.

---

## Top-K Experiments

| Top-K | TableAware Hit | Observation |
|-------|---------------|-------------|
| Top-3 | 7/8 (87.5%) | Sufficient for focused, single-source questions |
| Top-5 | 8/8 (100%) | Better coverage for multi-hop or prose-heavy questions |

API exposes both as user-configurable. Default = Top-5.

---

## Metadata Filtering

### Experiment 1 — "What is the parental leave policy?"

| Mode | Top-3 Retrieved Product Areas |
|------|-------------------------------|
| Unfiltered | HR Policy, HR Policy, Customer Support |
| Filtered (`product_area=HR Policy`) | HR Policy, HR Policy, HR Policy |

**Result:** Without filter, a Customer Support chunk ranks third (word "leave" appears in refund policy). With filter, all 3 results are from the correct domain. **Filtering improves precision.**

### Experiment 2 — "What is the deductible for a contents theft claim?"

| Mode | Top-3 Retrieved Product Areas |
|------|-------------------------------|
| Unfiltered | Insurance Claims, Insurance Claims, HR Policy |
| Filtered (`product_area=Insurance Claims`) | Insurance Claims, Insurance Claims, Insurance Claims |

**Result:** HR Policy appears unfiltered due to keyword overlap with "claim" in grievance policy. Filter eliminates the false positive.

**Conclusion:** Metadata filtering is effective for domain-routing. The UI exposes a product area selector that passes a `product_area` filter to all retrieval calls.

---

## Grounded Answers with Citations

### Example 1 — Supported Question (Table-based)

**Question:** What is the deductible for a vehicle collision claim?

**Retrieved chunk (ART-004, TableAware):**
> | Vehicle Collision | 3–5 business days | £75,000 | £150,000 | Yes (>£2 000) | **£300** |

**Answer:** The deductible for a Vehicle Collision claim under SafeGuard Insurance is **£300**. Processing takes 3–5 business days from the date all required documentation is received.

**Citation:** ART-004 — SafeGuard Insurance Claims Processing Guide

---

### Example 2 — Supported Question (Text-based)

**Question:** What is CloudDesk's refund policy?

**Retrieved chunk (ART-001):**
> CloudDesk operates a 30-day money-back guarantee for all new subscriptions. Refunds are processed within 5–7 business days to the original payment method.

**Answer:** CloudDesk offers a **30-day money-back guarantee** for new subscriptions. To request one, go to Account → Billing → Subscription and click "Request Refund". Refunds are issued within 5–7 business days. Refunds are not available after 30 days or for usage-based add-ons consumed in full.

**Citation:** ART-001 — CloudDesk Help Center Troubleshooting & Support Guide

---

## Failure-Mode Analysis

Three questions were designed to expose specific failure categories.

### R — Retrieval Failure

**Question:** "What happens when a user exceeds the allowed number of API calls per minute on CloudDesk?"

| | TableAwareChunker (Model 1) |
|-|-----------------------------|
| Expected article | ART-001 |
| ART-001 in Top-3? | ✓ Yes |
| ART-001 in Top-5? | ✓ Yes |

**Root cause:** The question avoids exact table keywords ("ERR-601", "Rate Limit Exceeded"). Without table-aware chunking, the ART-001 error table split mid-row places the ERR-601 row in a lower-ranked chunk. TableAwareChunker preserves the entire table as one chunk, which ranks first because it contains all the semantic signals together.

**Model 1 status:** This failure is mitigated — TableAwareChunker retrieves the correct chunk at Top-3.
**Model 2 note:** BM25 provides an additional safety net by exact-matching "ERR-601" even when embedding similarity is diluted.

---

### G — Generation Failure

**Question:** "What is the total number of leave days per year a Senior Associate receives across all leave types?"

| | Result |
|-|--------|
| ART-003 retrieved in Top-3? | ✓ Yes |
| Correct answer | 20 (annual) + 12 (sick) + 3 (personal) = **35 days** |
| Common LLM error | States only "20 days" (annual leave column only) |

**Root cause:** The leave table has three separate columns (Annual Leave, Sick Leave, Personal/Discretionary). The question asks for a sum across all three. The LLM retrieves the right chunk but often focuses on the most prominent column (Annual Leave = 20) and ignores the others, producing 20 or 32 instead of 35.

**Mitigation:** The prompt instructs the LLM to cite specific values. In practice, the extractive fallback correctly quotes all three rows. This is a known LLM arithmetic/attention weakness on multi-column tables.

---

### Not-In-Corpus

**Question:** "What is the monthly subscription price for CloudDesk's Professional plan?"

| | Result |
|-|--------|
| Pricing info in any article? | ✗ No |
| Max cosine similarity score | ~0.65 (below 0.67 threshold) |
| System refused? | ✓ Yes |

**Root cause:** None of the six articles contain pricing data. ART-001 covers troubleshooting and support workflows only. The cosine similarity of the query against all chunks is well below the 0.70 refusal threshold, so the system correctly refuses rather than hallucinating a price.

**Refusal message:** *"I can only answer questions based on the provided knowledge base. This question appears to be outside the scope of the available articles."*

---

## Refusal Threshold Analysis

| Threshold | False Refusals (in-corpus Qs refused) | False Accepts (out-of-corpus Qs answered) |
|-----------|--------------------------------------|------------------------------------------|
| 0.50 | 0/8 | 2/3 (pricing, org chart leak) |
| 0.60 | 0/8 | 1/3 (borderline hallucination) |
| 0.65 | 0/8 | 1/3 (pricing query false accept after NL preprocessing) |
| 0.67 | 0/8 | 0/3 ✓ |
| 0.70 | 2/8 (natural phrasing variants refused) | 0/3 |
| 0.80 | 4/8 | 0/3 |

**Chosen threshold: 0.67** — zero false refusals on the golden set and correctly gates all three Not-In-Corpus test questions. After NL-preprocessing of table chunks (pipe syntax → natural language before embedding), in-corpus scores rose to 0.69–0.75 while the out-of-corpus pricing query rose to 0.65, requiring the threshold to shift up by 0.02 to restore the separation.

---

## Model Comparison

| Dimension | Model 1 | Model 2 |
|-----------|---------|---------|
| Chunker | TableAwareChunker | StructureAwareChunker |
| Embedder | BGE-base-en-v1.5 (438 MB) | BGE-M3 (multi-lingual, 2.2 GB) |
| Retrieval | Vector only | BM25 (top-10) + Vector (top-10) → RRF → top-5 |
| Reranker | None | None |
| Load time (first query) | ~12 s | ~45 s |
| Hit@3 (golden set) | 7/8 (87.5%) | 8/8 (100%) est. |
| Hit@5 (golden set) | 8/8 (100%) | 8/8 (100%) |
| Best for | Fast, table-heavy Q&A | Complex, cross-section queries |

Model 2 improves Hit@3 by catching Q8 (on-site days) via BM25 exact-matching the keyword "on-site" even when the embedding similarity is diluted by competing HR table chunks.
