
import json
import sys
from pathlib import Path

from generation.rag_pipeline import (
    answer_question,
    external_inference_allowed,
)


sys.stdout.reconfigure(
    encoding="utf-8"
)


TEST_CASES = [
    {
        "name": "English prose",
        "query": (
            "Why was the young seagull "
            "afraid to fly?"
        ),
        "subject": "english",
        "response_language": "english",
    },
    {
        "name": "Tamil response",
        "query": (
            "Why was the young seagull "
            "afraid to fly?"
        ),
        "subject": "english",
        "response_language": "tamil",
    },
    {
        "name": "Tanglish question",
        "query": (
            "seagull yen parakka bayapattathu?"
        ),
        "subject": "english",
        "response_language": "tanglish",
    },
    {
        "name": "Unverified Tamil poetry",
        "query": (
            "அன்னை மொழியின் சிறப்புகள் யாவை?"
        ),
        "subject": "tamil",
        "response_language": "tamil",
    },
    {
        "name": "Unverified mathematics",
        "query": (
            "கார்டீசியன் பெருக்கல் என்றால் என்ன?"
        ),
        "subject": "mathematics",
        "response_language": "tamil",
    },
    {
        "name": "Out-of-scope question",
        "query": (
            "How to repair a car engine?"
        ),
        "subject": None,
        "response_language": "english",
    },
]


def main():

    print("=" * 65)
    print("CURRICULUM RAG - END TO END TEST")
    print("=" * 65)

    external_allowed = (
        external_inference_allowed()
    )

    print(
        "External inference allowed:",
        external_allowed,
    )

    report = []

    for test in TEST_CASES:

        print("\n" + "=" * 65)
        print("TEST:", test["name"])
        print("Query:", test["query"])

        result = answer_question(
            query=test["query"],
            subject=test["subject"],
            response_language=test[
                "response_language"
            ],
        )

        print("Status:", result["status"])
        print("Reason:", result["reason"])

        print("\nAnswer:")
        print(result["answer"])

        print("\nCitations:")

        print(
            json.dumps(
                result["citations"],
                ensure_ascii=False,
                indent=4,
            )
        )

        print("Usage:", result["usage"])
        print("Latency:", result["latency"])

        if not external_allowed:

            assert result["status"] != "answered"

            assert (
                result["usage"]["total_tokens"]
                == 0
            )

        if test["subject"] in {
            "tamil",
            "mathematics",
        }:

            assert result["status"] == "refused"

        if result["status"] == "answered":

            assert result["citations"]

            assert all(
                citation["accuracy_verified"]
                for citation in result["citations"]
            )

        report.append({
            "test_name": test["name"],
            **result,
        })

    output_path = Path(
        "data/processed/rag_test_report.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("RAG TEST EXECUTION COMPLETED")
    print("=" * 65)

    print("Total tests:", len(report))

    for status in [
        "answered",
        "refused",
        "blocked",
        "error",
    ]:

        print(
            status.capitalize() + ":",
            sum(
                result["status"] == status
                for result in report
            ),
        )

    print("Report saved:", output_path)


if __name__ == "__main__":
    main()
