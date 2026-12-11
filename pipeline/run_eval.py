"""
Phase 3.2 — Extended evaluation runner
---------------------------------------
Run the full RAG pipeline against `evaluation/test_questions.json` and
write a metrics report.

Usage:
    python -m pipeline.run_eval
    python -m pipeline.run_eval --k 3 --out evaluation/results.json
    python -m pipeline.run_eval --questions custom_set.json

Output JSON shape:
    {
      "summary":      {...aggregates...},
      "per_question": [ {...} ],
      "config":       {"k": 5, "questions_path": "...", "ran_at": "...Z"}
    }

This is meant to be wired into CI: a regression in precision_at_k or
keyword_coverage between PRs should fail the build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

# Make `app` importable when this is invoked as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.eval_harness import evaluate  # noqa: E402
from app.rag_service import ask        # noqa: E402
from app.retrieval import retrieve     # noqa: E402
from app.config import settings        # noqa: E402


DEFAULT_QUESTIONS = os.path.join(
    os.path.dirname(__file__), "..", "evaluation", "test_questions.json"
)
DEFAULT_OUT = os.path.join(
    os.path.dirname(__file__), "..", "evaluation", "results.json"
)


def _load_questions(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of question objects")
    return data


def _print_summary(summary: dict) -> None:
    print()
    print("=" * 64)
    print(f"  RAG Evaluation Summary  (n={summary['n_questions']}, k={summary['k']})")
    print("=" * 64)
    rows = [
        ("Precision@k",         summary["precision_at_k"]),
        ("Recall@k",            summary["recall_at_k"]),
        ("MRR",                 summary["mrr"]),
        ("Keyword coverage",    summary["keyword_coverage"]),
        ("Answer relevance",    summary["answer_relevance"]),
        ("Context utilization", summary["context_utilization"]),
        ("Correct refusals",    summary.get("correct_refusal_rate")),
        ("False refusals",      summary.get("false_refusal_rate")),
    ]
    for name, val in rows:
        if val is None:
            print(f"  {name:<22}    n/a")
            continue
        bar = "█" * int(round(val * 30))
        print(f"  {name:<22} {val:>6.4f}  {bar}")
    lat = summary["latency_ms"]
    print(f"  Latency p50/p95/p99    {lat['p50']:>4} / {lat['p95']:>4} / {lat['p99']:>4} ms")
    print(f"  Cost total / per-q     ${summary['cost_usd_total']:.6f} / ${summary['cost_usd_per_question']:.6f}")
    print("=" * 64)


def _print_sweep(rows: list[dict]) -> None:
    if not rows or not rows[0]["n_should_refuse"]:
        return
    print("  Similarity floor sweep (floor alone, before the LLM):")
    print("    floor   answerable kept   near-miss/unanswerable blocked")
    for r in rows:
        print(f"    {r['threshold']:.2f}    {r['answerable_kept']:>6.2f}            {r['should_refuse_blocked']:>6.2f}")
    print("  Pick the highest floor that still keeps every answerable question.")
    print("=" * 64)


def _chunk_text_by_id() -> dict:
    """chunk_id -> text, from the index metadata the service retrieves from."""
    path = os.path.join(os.path.dirname(__file__), "..", "vector_store", "chunks_metadata.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return {c["chunk_id"]: c.get("text", "") for c in json.load(f)}
    except (OSError, ValueError, KeyError):
        return {}


def _make_ask_with_text():
    """
    Wrap ask() so each source carries its chunk text.

    The /ask response lists sources without their text (keeps the API
    payload small), which left context_utilization with nothing to compare
    and always 0.0. The eval needs the text, so we attach it here instead of
    changing the API response.
    """
    texts = _chunk_text_by_id()

    def _ask(question: str) -> dict:
        result = ask(question)
        result["retrieved_chunks"] = [
            dict(s, text=texts.get(s.get("chunk_id"), "")) for s in result.get("sources") or []
        ]
        return result

    return _ask


def _top_score(question: str) -> float:
    """Top dense cosine before the floor, for the threshold sweep."""
    chunks = retrieve(question, top_k=settings.retrieval_top_k)
    return max((c["score"] for c in chunks), default=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the extended RAG eval harness.")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS,
                        help="Path to test_questions.json (default: evaluation/test_questions.json)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="Output JSON path (default: evaluation/results.json)")
    parser.add_argument("--k", type=int, default=5, help="K for precision/recall/hit (default 5)")
    args = parser.parse_args()

    questions = _load_questions(args.questions)
    print(f"Loaded {len(questions)} questions from {args.questions}")
    print(f"Running pipeline (k={args.k})...")

    report = evaluate(questions, _make_ask_with_text(), k=args.k, score_fn=_top_score)
    report["config"] = {
        "k":              args.k,
        "questions_path": args.questions,
        "ran_at":         datetime.now(timezone.utc).isoformat(),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}")

    _print_summary(report["summary"])
    _print_sweep(report.get("threshold_sweep", []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
