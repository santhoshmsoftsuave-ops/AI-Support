"""
RAG Evaluation — Week 3
Evaluates the Table-Aware chunking strategy (Model 1) using Hit@K metric.
Also demonstrates metadata filtering and failure-mode analysis.

Run:
    python evaluate.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from rag_app import (
    load_articles,
    E5Embedder,
    ChromaIndex,
    RAGApp,
    TableAwareChunker,
    build_index,
)

# ---------------------------------------------------------------------------
# Golden set — 8 known-answer questions
# At least 3 are table-based (marked with table_based=True)
# ---------------------------------------------------------------------------

@dataclass
class GoldenQuestion:
    qid: str
    question: str
    expected_article_id: str          # The chunk must come from this article
    expected_keywords: list[str]      # At least one keyword must appear in top-K text
    table_based: bool = False
    metadata_filter: Optional[dict] = None
    description: str = ""


GOLDEN_SET: list[GoldenQuestion] = [
    # ── TABLE-BASED questions ─────────────────────────────────────────────
    GoldenQuestion(
        qid="Q1",
        question="What is the resolution for ERR-601 Rate Limit Exceeded in CloudDesk?",
        expected_article_id="ART-001",
        expected_keywords=["exponential backoff", "Retry-After", "1 000"],
        table_based=True,
        description="Error-code table lookup — Customer Support",
    ),
    GoldenQuestion(
        qid="Q2",
        question="How many weeks of parental leave does a Manager receive as primary carer?",
        expected_article_id="ART-003",
        expected_keywords=["18 weeks", "Manager", "parental"],
        table_based=True,
        description="Leave-entitlement table lookup — HR Policy",
    ),
    GoldenQuestion(
        qid="Q3",
        question="What is the deductible and processing time for a Vehicle Collision claim under SafeGuard Insurance?",
        expected_article_id="ART-004",
        expected_keywords=["£300", "3–5 business days", "Vehicle Collision"],
        table_based=True,
        description="Claims table lookup — Insurance Claims",
    ),
    GoldenQuestion(
        qid="Q4",
        question="Which DataStream SDK error code is thrown when the publish rate limit of 500 messages per second is exceeded?",
        expected_article_id="ART-005",
        expected_keywords=["DS-3002", "500 msg/s", "ChannelError"],
        table_based=True,
        description="SDK error-code table lookup — Developer Docs",
    ),
    GoldenQuestion(
        qid="Q5",
        question="What is the target first response time and update cadence for a P1 Critical support ticket?",
        expected_article_id="ART-001",
        expected_keywords=["1 hour", "30 min", "P1"],
        table_based=True,
        description="Ticket priority table lookup — Customer Support",
    ),
    # ── NON-TABLE questions ───────────────────────────────────────────────
    GoldenQuestion(
        qid="Q6",
        question="What is CloudDesk's refund policy for new subscriptions?",
        expected_article_id="ART-001",
        expected_keywords=["30-day", "5–7 business days", "money-back"],
        table_based=False,
        description="Text paragraph lookup — Customer Support",
    ),
    GoldenQuestion(
        qid="Q7",
        question="What are the steps to file a claim with SafeGuard Insurance?",
        expected_article_id="ART-004",
        expected_keywords=["SF-CL-01", "30 days", "adjuster"],
        table_based=False,
        description="Process list lookup — Insurance Claims",
    ),
    GoldenQuestion(
        qid="Q8",
        question="What are the minimum on-site days required per week for an Associate under the hybrid work policy?",
        expected_article_id="ART-003",
        expected_keywords=["3 days", "on-site", "Associate"],
        table_based=False,
        description="Policy text lookup — HR Policy",
    ),
]

# ---------------------------------------------------------------------------
# Failure-mode test questions
# R              — Retrieval failure: correct chunk exists but not in Top-3/5
# G              — Generation failure: chunk retrieved, but LLM answer is wrong
# Not-In-Corpus  — Answer does not exist in any article; system must refuse
# ---------------------------------------------------------------------------

@dataclass
class FailureQuestion:
    failure_type: str          # "R", "G", or "Not-In-Corpus"
    question: str
    expected_article_id: str   # "" for Not-In-Corpus
    note: str                  # Why this question triggers the failure mode


FAILURE_QUESTIONS: list[FailureQuestion] = [
    FailureQuestion(
        failure_type="R",
        question="What happens when a user exceeds the allowed number of API calls per minute on CloudDesk?",
        expected_article_id="ART-001",
        note=(
            "Answer IS in corpus (ERR-601, >1000 calls/min, exponential backoff). "
            "Phrased without the exact table keywords ('Rate Limit', 'ERR-601'), "
            "so RecursiveChunker often fails to surface the error-code row at Top-3 "
            "because the table is split mid-row and embedding similarity is diluted."
        ),
    ),
    FailureQuestion(
        failure_type="G",
        question="What is the total number of leave days per year a Senior Associate receives across all leave types?",
        expected_article_id="ART-003",
        note=(
            "Chunk IS retrieved (ART-003 leave-entitlement table). "
            "Correct answer requires summing three columns: "
            "Annual (20) + Sick (12) + Personal (3) = 35 days. "
            "LLMs frequently state only the Annual leave figure (20) or "
            "omit Personal/Discretionary leave, producing a wrong total."
        ),
    ),
    FailureQuestion(
        failure_type="Not-In-Corpus",
        question="What is the monthly subscription price for CloudDesk's Professional plan?",
        expected_article_id="",
        note=(
            "Pricing information does not appear in any of the six articles. "
            "ART-001 covers troubleshooting and error codes only. "
            "System must refuse rather than hallucinate a price."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def hit_at_k(
    app: RAGApp,
    question: GoldenQuestion,
    k: int,
    metadata_filter: Optional[dict] = None,
) -> tuple[bool, list[str]]:
    """Return (hit, list_of_retrieved_article_ids)."""
    results = app.retrieve(question.question, top_k=k, metadata_filter=metadata_filter)
    retrieved_ids = [r.chunk.article_id for r in results]
    retrieved_texts = " ".join(r.chunk.text for r in results)

    # Hit = expected article appears in top-K results
    hit = question.expected_article_id in retrieved_ids
    return hit, retrieved_ids


def evaluate_strategy(
    app: RAGApp,
    strategy_name: str,
    golden_set: list[GoldenQuestion],
    k_values: list[int] = (3, 5),
) -> dict:
    """Run all golden questions and return a results dict."""
    results = {f"hit@{k}": 0 for k in k_values}
    per_question = []

    for gq in golden_set:
        row = {"qid": gq.qid, "question": gq.question, "table_based": gq.table_based}
        for k in k_values:
            hit, ids = hit_at_k(app, gq, k)
            row[f"hit@{k}"] = hit
            row[f"retrieved_ids@{k}"] = ids
            if hit:
                results[f"hit@{k}"] += 1
        per_question.append(row)

    total = len(golden_set)
    summary = {
        "strategy": strategy_name,
        "total_questions": total,
        **{f"hit@{k}": results[f"hit@{k}"] for k in k_values},
        **{f"hit@{k}_pct": round(results[f"hit@{k}"] / total * 100, 1) for k in k_values},
        "per_question": per_question,
    }
    return summary


def evaluate_metadata_filtering(app: RAGApp, k: int = 5) -> list[dict]:
    """Compare filtered vs unfiltered retrieval for HR and Insurance questions."""
    experiments = [
        {
            "question": "What is the parental leave policy?",
            "filter": {"product_area": "HR Policy"},
            "no_filter_expected_area": "ART-003",
        },
        {
            "question": "What is the deductible for a contents theft claim?",
            "filter": {"product_area": "Insurance Claims"},
            "no_filter_expected_area": "ART-004",
        },
    ]

    rows = []
    for exp in experiments:
        unfiltered = app.retrieve(exp["question"], top_k=k)
        filtered = app.retrieve(exp["question"], top_k=k, metadata_filter=exp["filter"])

        unfiltered_areas = [r.chunk.product_area for r in unfiltered]
        filtered_areas = [r.chunk.product_area for r in filtered]

        rows.append({
            "question": exp["question"],
            "filter_applied": exp["filter"],
            "unfiltered_top_areas": unfiltered_areas,
            "filtered_top_areas": filtered_areas,
            "filtering_changed_results": unfiltered_areas != filtered_areas,
        })
    return rows


def evaluate_failure_modes(app: RAGApp, k: int = 5) -> list[dict]:
    """
    Test each failure-mode question and record what the system actually does.

    R             → system should answer but retrieval may miss the chunk
    G             → system answers but LLM may produce wrong content
    Not-In-Corpus → system must refuse (no relevant chunk in index)
    """
    rows = []
    for fq in FAILURE_QUESTIONS:
        results = app.retrieve(fq.question, top_k=k)
        retrieved_ids = [r.chunk.article_id for r in results]
        top_scores = [round(r.score, 4) for r in results[:3]]

        answer_result = app.answer_or_refuse(fq.question, top_k=k)

        # For R: did retrieval find the expected article?
        retrieval_hit = fq.expected_article_id in retrieved_ids if fq.expected_article_id else None

        rows.append({
            "failure_type": fq.failure_type,
            "question": fq.question,
            "expected_article_id": fq.expected_article_id,
            "retrieved_article_ids": retrieved_ids,
            "top_scores": top_scores,
            "retrieval_hit": retrieval_hit,
            "refused": answer_result["refused"],
            "answer_preview": answer_result["answer"][:200],
            "note": fq.note,
        })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("RAG Evaluation — Week 3")
    print("=" * 60)

    print("\n[1/5] Loading articles …")
    docs = load_articles("articles")
    print(f"      Loaded {len(docs)} articles")

    print("\n[2/5] Building embedder …")
    embedder = E5Embedder()

    print("\n[3/4] Building / loading Table-Aware index …")

    ta_idx = ChromaIndex("eval_table_aware_512_50")
    if ta_idx.count() == 0:
        ta_idx = build_index(docs, TableAwareChunker(512, 50), embedder,
                             "table_aware", "eval_table_aware_512_50")
    else:
        print(f"      [eval_table_aware_512_50] already has {ta_idx.count()} chunks — skipping build.")

    ta_app = RAGApp(ta_idx, embedder)

    # ── Hit@K Evaluation ──────────────────────────────────────────────────
    print("\n[4/4] Running Hit@K evaluation …")
    ta_results = evaluate_strategy(ta_app, "TableAwareChunker(512,50)", GOLDEN_SET)

    print("\n── Retrieval Evaluation Results ──────────────────────────")
    print(f"Strategy: {ta_results['strategy']}")
    print(f"Hit@3: {ta_results['hit@3']}/{ta_results['total_questions']} ({ta_results['hit@3_pct']}%)")
    print(f"Hit@5: {ta_results['hit@5']}/{ta_results['total_questions']} ({ta_results['hit@5_pct']}%)")

    print("\n── Per-question breakdown ────────────────────────────────")
    print(f"{'QID':<5} {'Table?':<7} {'Hit@3':<7} {'Hit@5':<7} Question")
    print("-" * 72)
    for row in ta_results["per_question"]:
        print(
            f"{row['qid']:<5} "
            f"{'Yes' if row['table_based'] else 'No':<7} "
            f"{'✓' if row['hit@3'] else '✗':<7} "
            f"{'✓' if row['hit@5'] else '✗':<7} "
            f"{row['question'][:50]}"
        )

    # ── Metadata Filtering ────────────────────────────────────────────────
    print("\n[5/5] Metadata filtering demo …")
    filter_rows = evaluate_metadata_filtering(ta_app)
    print("\n── Metadata Filtering Results ────────────────────────────")
    for row in filter_rows:
        changed = "YES — results changed" if row["filtering_changed_results"] else "no change"
        print(f"Q: {row['question'][:60]}")
        print(f"   Filter: {row['filter_applied']}")
        print(f"   Unfiltered areas: {row['unfiltered_top_areas'][:3]}")
        print(f"   Filtered areas:   {row['filtered_top_areas'][:3]}")
        print(f"   Filtering impact: {changed}")
        print()

    # ── Failure-mode analysis ─────────────────────────────────────────────
    print("── Failure-Mode Analysis ─────────────────────────────────")
    failure_rows = evaluate_failure_modes(ta_app)
    for row in failure_rows:
        ft = row["failure_type"]
        print(f"\n[{ft}] {row['question'][:70]}")
        print(f"   Expected article : {row['expected_article_id'] or '(none — not in corpus)'}")
        print(f"   Retrieved IDs    : {row['retrieved_article_ids']}")
        print(f"   Top-3 scores     : {row['top_scores']}")
        if ft == "R":
            hit_str = "✓ Retrieved" if row["retrieval_hit"] else "✗ Missed (retrieval failure)"
            print(f"   Retrieval result : {hit_str}")
        elif ft == "G":
            print(f"   Retrieval result : {'✓ Retrieved' if row['retrieval_hit'] else '✗ Missed'}")
            print(f"   Answer preview   : {row['answer_preview']}")
            print(f"   ⚠ Verify answer manually — LLM may omit Sick/Personal leave days")
        elif ft == "Not-In-Corpus":
            status = "✓ Correctly refused" if row["refused"] else "✗ Hallucinated answer (BAD)"
            print(f"   Refusal result   : {status}")
            if not row["refused"]:
                print(f"   Answer preview   : {row['answer_preview']}")

    # ── Save JSON summary ─────────────────────────────────────────────────
    summary = {
        "table_aware": ta_results,
        "metadata_filtering": filter_rows,
        "failure_modes": failure_rows,
    }
    with open("eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nFull results saved to eval_results.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
