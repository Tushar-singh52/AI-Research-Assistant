"""
Offline RAG retrieval benchmark comparing dense-only vs hybrid (BM25 + dense + RRF).

Run from backend/:
    .\\venv\\Scripts\\python.exe -m eval.run_eval
"""
from __future__ import annotations

import json
import os
import time

from app.services import paper_registry, rag_service, vector_store

BENCHMARK_QUERIES = [
    {"query": "What is Paizy and how does it combine credit with UPI?", "expected_terms": ["paizy", "credit", "upi"]},
    {"query": "How does Paizy generate revenue or unit economics?", "expected_terms": ["revenue", "merchant", "fee", "interest"]},
    {"query": "What problem does Paizy solve for young consumers?", "expected_terms": ["credit", "gen", "access", "card"]},
    {"query": "How does the credit line onboarding or repayment work?", "expected_terms": ["repay", "limit", "kyc", "upi"]},
    {"query": "What is the go-to-market or growth strategy?", "expected_terms": ["market", "user", "growth", "merchant"]},
]


def evaluate_mode(paper_ids: list[str], mode: str, top_k: int = 5) -> dict:
    hits = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []

    for item in BENCHMARK_QUERIES:
        t0 = time.perf_counter()
        results = vector_store.similarity_search(paper_ids, item["query"], top_k=top_k, mode=mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        first_hit_rank = None
        for rank, (doc, _score) in enumerate(results, start=1):
            text_l = doc.page_content.lower()
            if any(term in text_l for term in item["expected_terms"]):
                first_hit_rank = rank
                break

        if first_hit_rank is not None:
            hits += 1
            mrr_sum += 1.0 / first_hit_rank

    n = len(BENCHMARK_QUERIES)
    return {
        "mode": mode,
        "top_k": top_k,
        "num_queries": n,
        "hit_rate_at_k": round(hits / n, 4),
        "mrr_at_k": round(mrr_sum / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
    }


def main() -> None:
    upload_path = os.path.join("app", "data", "uploads", "Paizy_Concept.pdf")
    existing = paper_registry.get_by_filename("Paizy_Concept.pdf")
    if existing and vector_store.load_index(existing.paper_id) is not None:
        paper_ids = [existing.paper_id]
    elif os.path.isfile(upload_path):
        paper = rag_service.ingest_paper(upload_path, "Paizy_Concept.pdf")
        paper_ids = [paper.paper_id]
    else:
        raise FileNotFoundError("Paizy_Concept.pdf not found in app/data/uploads")

    dense_report = evaluate_mode(paper_ids, mode="dense", top_k=5)
    hybrid_report = evaluate_mode(paper_ids, mode="hybrid", top_k=5)

    report = {"paper_ids": paper_ids, "dense": dense_report, "hybrid": hybrid_report}
    out_path = os.path.join("eval", "results.json")
    os.makedirs("eval", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
