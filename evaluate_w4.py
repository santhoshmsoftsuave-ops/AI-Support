"""
RAG Evaluation — Week 4
Baseline (vector-only) vs BM25+RRF improvement on a 12-question golden set.
Measures Hit@3 (chunk_id level) and p50 latency before and after.

Run:
    python evaluate_w4.py
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rag_app import (
    load_articles,
    E5Embedder,
    ChromaIndex,
    RAGApp,
    TableAwareChunker,
    BM25Retriever,
    rrf_fusion,
    RetrievalResult,
    build_index,
)

GOLDEN_SET_PATH = Path("golden_set.jsonl")
COLLECTION_NAME = "table_aware_row_512_50"


# ---------------------------------------------------------------------------
# Load golden set
# ---------------------------------------------------------------------------

@dataclass
class GoldenQuestion:
    qid: str
    question: str
    chunk_id: str
    article_id: str
    has_identifier: bool
    identifier: str
    type: str


def load_golden_set(path: Path) -> list[GoldenQuestion]:
    questions = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            questions.append(GoldenQuestion(**d))
    return questions


# ---------------------------------------------------------------------------
# Baseline retriever — vector only (Model 1 / RAGApp)
# ---------------------------------------------------------------------------

def run_baseline(app: RAGApp, questions: list[GoldenQuestion], top_k: int = 3):
    results = []
    latencies = []
    for gq in questions:
        t0 = time.perf_counter()
        retrieved = app.retrieve(gq.question, top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        retrieved_chunk_ids = [r.chunk.chunk_id for r in retrieved]
        hit = gq.chunk_id in retrieved_chunk_ids
        rank = (retrieved_chunk_ids.index(gq.chunk_id) + 1) if hit else None
        results.append({
            "qid": gq.qid,
            "question": gq.question,
            "expected_chunk_id": gq.chunk_id,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "hit": hit,
            "rank": rank,
            "latency_ms": round(latency_ms, 1),
            "has_identifier": gq.has_identifier,
            "identifier": gq.identifier,
        })
    return results, latencies


# ---------------------------------------------------------------------------
# Improved retriever — BM25 + Vector → RRF (one change only)
# ---------------------------------------------------------------------------

class BM25RRFRetriever:
    """Vector search + BM25 fused with RRF. Same index and embedder as baseline."""

    def __init__(self, index: ChromaIndex, embedder: E5Embedder, bm25: BM25Retriever):
        self.index = index
        self.embedder = embedder
        self.bm25 = bm25

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        bm25_raw = self.bm25.search(query, top_k=10)
        vec_results = self.index.search(query, self.embedder, top_k=10)
        fused = rrf_fusion(bm25_raw, vec_results)[:top_k]
        return [
            RetrievalResult(chunk=chunk, score=score, rank=i + 1)
            for i, (chunk, score) in enumerate(fused)
        ]


def run_improved(retriever: BM25RRFRetriever, questions: list[GoldenQuestion], top_k: int = 3):
    results = []
    latencies = []
    for gq in questions:
        t0 = time.perf_counter()
        retrieved = retriever.retrieve(gq.question, top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        retrieved_chunk_ids = [r.chunk.chunk_id for r in retrieved]
        hit = gq.chunk_id in retrieved_chunk_ids
        rank = (retrieved_chunk_ids.index(gq.chunk_id) + 1) if hit else None
        results.append({
            "qid": gq.qid,
            "question": gq.question,
            "expected_chunk_id": gq.chunk_id,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "hit": hit,
            "rank": rank,
            "latency_ms": round(latency_ms, 1),
            "has_identifier": gq.has_identifier,
            "identifier": gq.identifier,
        })
    return results, latencies


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def p50(latencies: list[float]) -> float:
    return round(statistics.median(latencies), 1)


def hit_rate(results: list[dict]) -> tuple[int, int, float]:
    hits = sum(1 for r in results if r["hit"])
    total = len(results)
    return hits, total, round(hits / total * 100, 1)


def classify_failures(baseline_results: list[dict], golden: list[GoldenQuestion]) -> list[dict]:
    """For each miss, classify as R (retrieval failure) and note why."""
    gq_map = {gq.qid: gq for gq in golden}
    failures = []
    for r in baseline_results:
        if r["hit"]:
            continue
        gq = gq_map[r["qid"]]
        reason = (
            f"Expected chunk '{gq.chunk_id}' not in top-3. "
            f"Got: {r['retrieved_chunk_ids']}. "
        )
        if gq.has_identifier:
            reason += (
                f"Query contains exact identifier '{gq.identifier}' — "
                "BM25 keyword match would surface this directly."
            )
        else:
            reason += "Semantic mismatch — retrieved chunks are topically adjacent but wrong."
        failures.append({
            "qid": r["qid"],
            "question": r["question"],
            "failure_type": "R",
            "expected_chunk_id": gq.chunk_id,
            "retrieved_chunk_ids": r["retrieved_chunk_ids"],
            "has_identifier": gq.has_identifier,
            "identifier": gq.identifier,
            "evidence": reason,
        })
    return failures


def compare_results(baseline: list[dict], improved: list[dict]) -> list[dict]:
    imp_map = {r["qid"]: r for r in improved}
    rows = []
    for b in baseline:
        i = imp_map[b["qid"]]
        rows.append({
            "qid": b["qid"],
            "question": b["question"][:60],
            "baseline_hit": b["hit"],
            "improved_hit": i["hit"],
            "baseline_rank": b["rank"],
            "improved_rank": i["rank"],
            "status": (
                "Fixed" if (not b["hit"] and i["hit"]) else
                "Broken" if (b["hit"] and not i["hit"]) else
                "Still miss" if (not b["hit"] and not i["hit"]) else
                "Hit (both)"
            ),
        })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("RAG Evaluation — Week 4")
    print("Baseline: vector-only  |  Improved: BM25 + Vector → RRF")
    print("=" * 65)

    # ── Load golden set ───────────────────────────────────────────
    golden = load_golden_set(GOLDEN_SET_PATH)
    print(f"\nGolden set: {len(golden)} questions loaded from {GOLDEN_SET_PATH}")

    # ── Load articles and embedder ────────────────────────────────
    docs = load_articles("articles")
    embedder = E5Embedder()

    # ── Load or build vector index ────────────────────────────────
    idx = ChromaIndex(COLLECTION_NAME)
    if idx.count() == 0:
        print(f"Building index '{COLLECTION_NAME}' …")
        idx = build_index(docs, TableAwareChunker(512, 50), embedder,
                          "table_aware", COLLECTION_NAME)
    else:
        print(f"Index '{COLLECTION_NAME}' loaded — {idx.count()} chunks")

    baseline_app = RAGApp(idx, embedder)

    # ── Build BM25 from same chunked documents ────────────────────
    print("Building BM25 index from same chunks …")
    all_chunks = []
    chunker = TableAwareChunker(512, 50)
    for filename, text in docs:
        all_chunks.extend(chunker.chunk_document(text, filename))
    bm25 = BM25Retriever(all_chunks)
    print(f"BM25 index built over {len(all_chunks)} chunks")

    improved_retriever = BM25RRFRetriever(idx, embedder, bm25)

    # ── BASELINE run ──────────────────────────────────────────────
    print("\n[BASELINE] Running 12 questions with vector-only retrieval …")
    baseline_results, baseline_latencies = run_baseline(baseline_app, golden, top_k=3)

    b_hits, b_total, b_pct = hit_rate(baseline_results)
    b_p50 = p50(baseline_latencies)
    print(f"  Hit@3: {b_hits}/{b_total} ({b_pct}%)")
    print(f"  p50 latency: {b_p50} ms")

    # ── Inspect failures ──────────────────────────────────────────
    failures = classify_failures(baseline_results, golden)
    print(f"\n[FAILURES] {len(failures)} misses in baseline")
    for f in failures:
        print(f"  [{f['failure_type']}] {f['qid']}: {f['question'][:55]}")
        print(f"       Expected: {f['expected_chunk_id']}")
        print(f"       Got:      {f['retrieved_chunk_ids']}")
        print(f"       Evidence: {f['evidence'][:120]}")

    # ── Failure tally ─────────────────────────────────────────────
    r_count = sum(1 for f in failures if f["failure_type"] == "R")
    g_count = sum(1 for f in failures if f["failure_type"] == "G")
    nic_count = sum(1 for f in failures if f["failure_type"] == "Not-In-Corpus")
    print(f"\n[TALLY] R={r_count}  G={g_count}  Not-In-Corpus={nic_count}")

    # ── IMPROVED run ──────────────────────────────────────────────
    print("\n[IMPROVED] Running 12 questions with BM25 + Vector → RRF …")
    improved_results, improved_latencies = run_improved(improved_retriever, golden, top_k=3)

    i_hits, i_total, i_pct = hit_rate(improved_results)
    i_p50 = p50(improved_latencies)
    print(f"  Hit@3: {i_hits}/{i_total} ({i_pct}%)")
    print(f"  p50 latency: {i_p50} ms")

    # ── Per-question comparison ───────────────────────────────────
    comparison = compare_results(baseline_results, improved_results)
    print("\n[COMPARISON] Per-question results:")
    print(f"  {'QID':<5} {'Baseline':<10} {'Improved':<10} {'Status':<12} Question")
    print("  " + "-" * 70)
    for row in comparison:
        b_sym = "✓" if row["baseline_hit"] else "✗"
        i_sym = "✓" if row["improved_hit"] else "✗"
        print(f"  {row['qid']:<5} {b_sym:<10} {i_sym:<10} {row['status']:<12} {row['question']}")

    # ── Shipping decision ─────────────────────────────────────────
    hit_delta = i_pct - b_pct
    latency_delta = i_p50 - b_p50
    ship = hit_delta > 0 and latency_delta < 100
    print("\n[SHIPPING DECISION]")
    print(f"  Hit@3:    {b_pct}% → {i_pct}%  (Δ {hit_delta:+.1f}%)")
    print(f"  p50:      {b_p50} ms → {i_p50} ms  (Δ {latency_delta:+.1f} ms)")
    print(f"  Decision: {'SHIP ✓' if ship else 'DO NOT SHIP ✗'}")
    if ship:
        print(f"  Reason:   Retrieval improved by {hit_delta:.1f}% with acceptable latency increase.")
    else:
        print(f"  Reason:   No hit-rate improvement or latency increase too large.")

    # ── Save JSON ─────────────────────────────────────────────────
    output = {
        "golden_set_size": len(golden),
        "baseline": {
            "retriever": "vector-only (E5Embedder + ChromaDB cosine)",
            "hit@3": b_hits,
            "hit@3_pct": b_pct,
            "p50_ms": b_p50,
            "results": baseline_results,
        },
        "failures": failures,
        "failure_tally": {"R": r_count, "G": g_count, "Not-In-Corpus": nic_count},
        "improvement": "BM25 (top-10) + Vector (top-10) → RRF → top-3",
        "improved": {
            "retriever": "BM25 + Vector → RRF (same index and embedder)",
            "hit@3": i_hits,
            "hit@3_pct": i_pct,
            "p50_ms": i_p50,
            "results": improved_results,
        },
        "comparison": comparison,
        "shipping_decision": {
            "ship": ship,
            "hit_delta_pct": round(hit_delta, 1),
            "latency_delta_ms": round(latency_delta, 1),
        },
    }
    with open("eval_results_w4.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nFull results saved to eval_results_w4.json")
    print("=" * 65)


if __name__ == "__main__":
    main()
