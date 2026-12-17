
import json
import time
import logging

from pathlib import Path
from statistics import mean

from retrieval.retrieval_pipeline import (
    retrieve_context,
)

from generation.relevance_gate import (
    validate_contexts,
)


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR / "evaluation"
    / "evaluation_dataset.json"
)

REPORT_PATH = (
    BASE_DIR / "data" / "processed"
    / "retrieval_evaluation_report.json"
)

TOP_K = 4
CANDIDATE_K = 10


def load_dataset():

    return json.loads(
        DATASET_PATH.read_text(
            encoding="utf-8"
        )
    )


def calculate_metrics(expected_pages, contexts):

    expected = set(expected_pages)

    if not expected:
        return None

    retrieved = [
        context["metadata"].get("pdf_page")
        for context in contexts
    ]

    matched = expected.intersection(retrieved)

    reciprocal_rank = 0.0

    for rank, page in enumerate(
        retrieved,
        start=1,
    ):

        if page in expected:

            reciprocal_rank = 1.0 / rank
            break

    return {
        "hit_rate": float(bool(matched)),
        "recall": len(matched) / len(expected),
        "reciprocal_rank": reciprocal_rank,
    }


def evaluate_case(case, verified_only):

    started_at = time.perf_counter()

    result = retrieve_context(
        query=case["query"],
        subject=case.get("subject"),
        medium=case.get("medium"),
        verified_only=verified_only,
        candidate_k=CANDIDATE_K,
        top_k=TOP_K,
    )

    contexts = result["contexts"]

    gate = validate_contexts(
        contexts,
        verified_only=verified_only,
    )

    metadata_valid = all(
        (
            case.get("subject") is None
            or context["metadata"].get("subject")
            == case["subject"]
        )
        and (
            case.get("medium") is None
            or context["metadata"].get("medium")
            == case["medium"]
        )
        for context in contexts
    )

    verification_valid = all(
        context["metadata"].get(
            "accuracy_verified"
        ) is True
        for context in contexts
    ) if verified_only else None

    metrics = None

    if case["expected_behavior"] == "answer":

        metrics = calculate_metrics(
            case.get("expected_pdf_pages", []),
            contexts,
        )

    return {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "verified_only": verified_only,
        "expected_behavior": case[
            "expected_behavior"
        ],
        "reference_status": case.get(
            "reference_status"
        ),
        "expected_pdf_pages": case.get(
            "expected_pdf_pages", []
        ),
        "retrieved_contexts": len(contexts),
        "metadata_valid": metadata_valid,
        "verification_valid": verification_valid,
        "relevance_accepted": gate["accepted"],
        "relevance_reason": gate["reason"],
        "best_score": gate.get("best_score"),
        "metrics": metrics,
        "latency_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
        "retrieved_sources": [
            {
                "rank": rank,
                "subject": context["metadata"].get(
                    "subject"
                ),
                "chapter": context["metadata"].get(
                    "chapter"
                ),
                "pdf_page": context["metadata"].get(
                    "pdf_page"
                ),
                "printed_page": context["metadata"].get(
                    "printed_page"
                ),
                "reranker_score": context.get(
                    "reranker_score"
                ),
                "accuracy_verified": context[
                    "metadata"
                ].get("accuracy_verified"),
            }
            for rank, context in enumerate(
                contexts,
                start=1,
            )
        ],
    }


def summarize(results):

    successful = [
        item for item in results
        if "error" not in item
    ]

    scored = [
        item["metrics"]
        for item in successful
        if item["metrics"] is not None
    ]

    confirmed = [
        item["metrics"]
        for item in successful
        if item["metrics"] is not None
        and item["reference_status"] == "confirmed"
    ]

    out_of_scope = [
        item for item in successful
        if item["expected_behavior"] == "refuse"
    ]

    in_scope = [
        item for item in successful
        if item["expected_behavior"] == "answer"
    ]

    with_context = [
        item for item in successful
        if item["retrieved_contexts"] > 0
    ]

    def average_metrics(items):

        if not items:
            return None

        return {
            "hit_rate_at_4": round(
                mean(x["hit_rate"] for x in items),
                4,
            ),
            "recall_at_4": round(
                mean(x["recall"] for x in items),
                4,
            ),
            "mrr_at_4": round(
                mean(
                    x["reciprocal_rank"]
                    for x in items
                ),
                4,
            ),
        }

    return {
        "total_cases": len(results),
        "executed_cases": len(successful),
        "failed_cases": (
            len(results) - len(successful)
        ),
        "cases_with_context": len(with_context),
        "metadata_filter_violations": sum(
            not item["metadata_valid"]
            for item in successful
        ),
        "verification_violations": sum(
            item["verification_valid"] is False
            for item in successful
        ),
        "provisional_scored_cases": len(scored),
        "provisional_metrics": average_metrics(
            scored
        ),
        "confirmed_scored_cases": len(confirmed),
        "confirmed_metrics": average_metrics(
            confirmed
        ),
        "in_scope_cases": len(in_scope),
        "in_scope_accepted": sum(
            item["relevance_accepted"]
            for item in in_scope
        ),
        "out_of_scope_cases": len(out_of_scope),
        "out_of_scope_rejected": sum(
            not item["relevance_accepted"]
            for item in out_of_scope
        ),
        "average_latency_seconds": (
            round(
                mean(
                    item["latency_seconds"]
                    for item in successful
                ),
                4,
            )
            if successful else None
        ),
    }


def run_evaluation(verified_only):

    dataset = load_dataset()

    mode = (
        "REVIEWED_METADATA_FILTER"
        if verified_only
        else "FULL_CURRICULUM"
    )

    print("\n" + "=" * 65)
    print(f"RETRIEVAL EVALUATION - {mode}")
    print("=" * 65)

    results = []

    for case in dataset:

        print(
            f"\n[{case['id']}] {case['query']}",
            flush=True,
        )

        try:

            result = evaluate_case(
                case,
                verified_only,
            )

            results.append(result)

            print(
                "Retrieved contexts:",
                result["retrieved_contexts"],
            )

            print(
                "Relevance accepted:",
                result["relevance_accepted"],
            )

            print(
                "Metrics:",
                result["metrics"],
            )

            print(
                "Latency:",
                result["latency_seconds"],
                "seconds",
            )

        except Exception as exc:

            logger.exception(
                "Evaluation failed: %s",
                case["id"],
            )

            results.append({
                "id": case["id"],
                "error": str(exc),
            })

    return {
        "mode": mode.lower(),
        "summary": summarize(results),
        "results": results,
    }


def main():

    started_at = time.perf_counter()

    development = run_evaluation(
        verified_only=False
    )

    verified = run_evaluation(
        verified_only=True
    )

    report = {
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "full_curriculum": development,
        "reviewed_metadata_filter": verified,
        "total_processing_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    print("\nFull curriculum:")

    print(
        json.dumps(
            development["summary"],
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReviewed metadata filter:")

    print(
        json.dumps(
            verified["summary"],
            ensure_ascii=False,
            indent=4,
        )
    )

    print(
        "\nTotal processing time:",
        report["total_processing_seconds"],
        "seconds",
    )

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    main()
