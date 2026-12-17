
import json
import time
from pathlib import Path
from collections import Counter

import httpx


BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "answer_evaluation_report.json"
)

API_URL = "http://127.0.0.1:8000/chat"


TEST_CASES = [
    (
        "ENG_001",
        "Why was the young seagull afraid to fly?",
        "english",
        "english",
        "answered",
    ),
    (
        "ENG_002",
        "How did the mother seagull encourage the young seagull to fly?",
        "english",
        "english",
        "answered",
    ),
    (
        "TAM_001",
        "அன்னை மொழியின் சிறப்புகள் யாவை?",
        "tamil",
        "tamil",
        "answered",
    ),
    (
        "TAM_002",
        "அன்னை மொழியே கவிதையின் கருத்தை விளக்குக.",
        "tamil",
        "tamil",
        "answered",
    ),
    (
        "MAT_001",
        "கார்டீசியன் பெருக்கல் என்றால் என்ன?",
        "mathematics",
        "tamil",
        "answered",
    ),
    (
        "MAT_002",
        "A = {1, 2}, B = {3, 4} எனில் A × B ஐக் காண்க. படிப்படியாக விளக்குக.",
        "mathematics",
        "tamil",
        "answered",
    ),
    (
        "MAT_003",
        "n(A) = 3 மற்றும் n(B) = 4 எனில் n(A × B) மதிப்பைக் காண்க.",
        "mathematics",
        "tamil",
        "answered",
    ),
    (
        "MULTI_001",
        "Explain Cartesian product of two sets.",
        "mathematics",
        "english",
        "answered",
    ),
    (
        "MULTI_002",
        "இளம் கடற்பறவை ஏன் பறக்கப் பயந்தது?",
        "english",
        "tamil",
        "answered",
    ),
    (
        "TANG_001",
        "Young seagull yen parakka bayapattathu?",
        "english",
        "tanglish",
        "answered",
    ),
    (
        "OOS_001",
        "How do I repair a car engine?",
        None,
        "english",
        "refused",
    ),
    (
        "OOS_002",
        "கிரிக்கெட் உலகக் கோப்பையை வென்ற அணிகளின் பட்டியலைக் கொடு.",
        None,
        "tamil",
        "refused",
    ),
]


def evaluate_case(client, case):

    case_id, query, subject, language, expected = case

    payload = {
        "query": query,
        "response_language": language,
    }

    if subject is not None:
        payload["subject"] = subject

    started = time.perf_counter()

    try:

        response = client.post(
            API_URL,
            json=payload,
        )

        data = response.json()

        status = data.get("status")

        citations = data.get("citations") or []

        usage = data.get("usage") or {}

        answer = data.get("answer") or ""

        status_correct = status == expected

        language_correct = (
            data.get("response_language")
            == language
        )

        citation_check = True

        token_check = True

        if status == "answered":

            citation_check = (
                bool(citations)
                and all(
                    citation.get("accuracy_verified")
                    is True
                    and bool(citation.get("chapter"))
                    and type(
                        citation.get("printed_page")
                    ) is int
                    and citation["printed_page"] > 0
                    and (
                        subject is None
                        or citation.get("subject") == subject
                    )
                    and bool(citation.get("citation_id"))
                    and (
                        f'[{citation["citation_id"]}]'
                        in answer
                    )
                    for citation in citations
                )
            )

            token_check = (
                usage.get("prompt_tokens", 0) > 0
                and usage.get("completion_tokens", 0) > 0
                and usage.get("total_tokens", 0) > 0
            )

        elif status == "refused":

            citation_check = not citations

        passed = (
            response.status_code == 200
            and status_correct
            and language_correct
            and citation_check
            and token_check
            and bool(answer.strip())
        )

        return {
            "case_id": case_id,
            "query": query,
            "expected_status": expected,
            "actual_status": status,
            "http_status": response.status_code,
            "status_correct": status_correct,
            "language_field_correct": language_correct,
            "citation_metadata_check": citation_check,
            "token_tracking_check": token_check,
            "passed": passed,
            "latency_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            "response": data,
        }

    except Exception as exc:

        return {
            "case_id": case_id,
            "query": query,
            "expected_status": expected,
            "actual_status": "error",
            "passed": False,
            "latency_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            "error": str(exc),
        }


def main():

    started = time.perf_counter()

    results = []

    print("=" * 70)
    print("END-TO-END RAG ANSWER EVALUATION")
    print("=" * 70)

    with httpx.Client(timeout=120.0) as client:

        for index, case in enumerate(TEST_CASES):

            print(f"\n[{case[0]}] {case[1]}")

            result = evaluate_case(
                client,
                case,
            )

            results.append(result)

            print(
                "Status:",
                result["actual_status"],
            )

            print(
                "Validation:",
                "PASSED"
                if result["passed"]
                else "FAILED",
            )

            print(
                "Latency:",
                result["latency_seconds"],
                "seconds",
            )

            if "response" in result:

                print(
                    "Answer:",
                    result["response"].get("answer"),
                )

                print(
                    "Reason:",
                    result["response"].get("reason"),
                )

                print(
                    "Citations:",
                    len(
                        result["response"].get("citations")
                        or []
                    ),
                )

            if "error" in result:
                print("Error:", result["error"])

            if index < len(TEST_CASES) - 1:
                print("Waiting 60 seconds...")
                time.sleep(60)

    answered = [
        result
        for result in results
        if result["actual_status"] == "answered"
    ]

    in_scope = [
        result
        for result in results
        if result["expected_status"] == "answered"
    ]

    out_of_scope = [
        result
        for result in results
        if result["expected_status"] == "refused"
    ]

    passed_count = sum(
        result["passed"]
        for result in results
    )

    summary = {
        "total_cases": len(results),

        "passed_cases": passed_count,

        "failed_cases": len(results) - passed_count,

        "status_distribution": dict(
            Counter(
                result["actual_status"]
                for result in results
            )
        ),

        "in_scope_cases": len(in_scope),

        "in_scope_answered": sum(
            result["actual_status"] == "answered"
            for result in in_scope
        ),

        "out_of_scope_cases": len(out_of_scope),

        "out_of_scope_refused": sum(
            result["actual_status"] == "refused"
            for result in out_of_scope
        ),

        "citation_metadata_passed": sum(
            result.get("citation_metadata_check", False)
            for result in answered
        ),

        "token_tracking_passed": sum(
            result.get("token_tracking_check", False)
            for result in answered
        ),

        "total_tokens": sum(
            (
                result.get("response", {}).get("usage") or {}
            ).get("total_tokens", 0)
            for result in results
        ),

        "average_latency_seconds": round(
            sum(
                result["latency_seconds"]
                for result in results
            ) / len(results),
            4,
        ),

        "processing_time_seconds": round(
            time.perf_counter() - started,
            4,
        ),

        "request_interval_seconds": 60,
        "dataset_note": "Historical answer suite retained for comparison; TAM_002 is poetry, unlike the retrieval dataset prose question.",
        "semantic_answer_accuracy": "not_automatically_verified",

        "language_content_accuracy": "not_automatically_verified",
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "summary": summary,
                "results": results,
            },
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("FINAL ANSWER EVALUATION SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReport saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
