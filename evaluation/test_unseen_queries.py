
import json
import time

from pathlib import Path

from retrieval.retrieval_pipeline import retrieve_context
from generation.relevance_gate import (
    validate_contexts,
    MIN_RELEVANCE_SCORE,
)


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "unseen_query_report.json"
)


TEST_CASES = [
    {
        "id": "UNSEEN_001",
        "query": "What prevented the young seagull from taking his first flight?",
        "subject": "english",
        "medium": "english",
        "expected_acceptance": True,
    },
    {
        "id": "UNSEEN_002",
        "query": "Seagull ku parakka en bayama irunthuchu?",
        "subject": "english",
        "medium": "english",
        "expected_acceptance": True,
    },
    {
        "id": "UNSEEN_003",
        "query": "அன்னை மொழி பாடலின் மையக்கருத்து என்ன?",
        "subject": "tamil",
        "medium": "tamil",
        "expected_acceptance": True,
    },
    {
        "id": "UNSEEN_004",
        "query": "இரு கணங்களின் கார்டீசியன் பெருக்கலை எவ்வாறு காணலாம்?",
        "subject": "mathematics",
        "medium": "tamil",
        "expected_acceptance": True,
    },
    {
        "id": "UNSEEN_005",
        "query": "Explain how to install Windows on a laptop.",
        "subject": None,
        "medium": None,
        "expected_acceptance": False,
    },
    {
        "id": "UNSEEN_006",
        "query": "பிரியாணி செய்வது எப்படி?",
        "subject": None,
        "medium": None,
        "expected_acceptance": False,
    },
    {
        "id": "UNSEEN_007",
        "query": "Mobile phone battery epdi replace panrathu?",
        "subject": None,
        "medium": None,
        "expected_acceptance": False,
    },
    {
        "id": "UNSEEN_008",
        "query": "Explain how a jet engine generates thrust.",
        "subject": "english",
        "medium": "english",
        "expected_acceptance": False,
    },
    {
        "id": "UNSEEN_009",
        "query": "முக்கோணத்தின் பரப்பளவைக் காணும் ஹெரான் சூத்திரத்தை விளக்குக.",
        "subject": "mathematics",
        "medium": "tamil",
        "expected_acceptance": False,
    },
    {
        "id": "UNSEEN_010",
        "query": "Write a Python program to connect to MongoDB.",
        "subject": None,
        "medium": None,
        "expected_acceptance": False,
    },
]


def main():

    started_at = time.perf_counter()

    results = []

    print("=" * 65)
    print("UNSEEN QUERY VALIDATION")
    print("=" * 65)

    print("Threshold:", MIN_RELEVANCE_SCORE)
    print("Collection: curriculum_active (full curriculum)")
    print("Total queries:", len(TEST_CASES))

    for case in TEST_CASES:

        case_started = time.perf_counter()

        print("\n" + "-" * 65)
        print(case["id"], case["query"])

        try:

            retrieval = retrieve_context(
                query=case["query"],
                subject=case["subject"],
                medium=case["medium"],
                verified_only=False,
                candidate_k=10,
                top_k=4,
            )

            contexts = retrieval["contexts"]

            raw_scores = [
                context["reranker_score"]
                for context in contexts
                if context.get("reranker_score")
                is not None
            ]

            raw_best_score = (
                max(raw_scores)
                if raw_scores else None
            )

            gate = validate_contexts(
                contexts,
                verified_only=False,
            )

            actual = gate["accepted"]

            passed = (
                actual
                == case["expected_acceptance"]
            )

            result = {
                **case,
                "actual_acceptance": actual,
                "raw_best_score": raw_best_score,
                "reason": gate["reason"],
                "retrieved_contexts": len(contexts),
                "passed": passed,
                "latency_seconds": round(
                    time.perf_counter()
                    - case_started,
                    4,
                ),
            }

            results.append(result)

            print(
                "Expected:",
                case["expected_acceptance"],
            )

            print("Actual:", actual)
            print("Raw best score:", raw_best_score)
            print("Reason:", gate["reason"])

            print(
                "Result:",
                "PASS" if passed else "FAIL",
            )

        except Exception as exc:

            results.append({
                **case,
                "passed": False,
                "error": str(exc),
            })

            print("ERROR:", str(exc))

    passed_count = sum(
        item["passed"]
        for item in results
    )

    error_count = sum(
        "error" in item
        for item in results
    )

    false_acceptances = sum(
        item.get("actual_acceptance") is True
        and item["expected_acceptance"] is False
        for item in results
    )

    false_rejections = sum(
        item.get("actual_acceptance") is False
        and item["expected_acceptance"] is True
        for item in results
    )

    summary = {
        "threshold": MIN_RELEVANCE_SCORE,
        "total_cases": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "runtime_errors": error_count,
        "false_acceptances": false_acceptances,
        "false_rejections": false_rejections,
        "provisional_gate_accuracy": round(
            passed_count / len(results) * 100,
            2,
        ),
        "total_processing_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    report = {
        "collection": "curriculum_active",
        "reference_status": "provisional",
        "summary": summary,
        "results": results,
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
    print("UNSEEN QUERY VALIDATION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReport saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
