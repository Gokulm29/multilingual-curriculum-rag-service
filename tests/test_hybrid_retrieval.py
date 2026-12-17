
import json
import sys
from pathlib import Path

from retrieval.hybrid_retriever import (
    hybrid_search,
)

from retrieval.sparse_retriever import (
    tokenize,
)

from retrieval.vector_store import (
    DEVELOPMENT_COLLECTION,
    VERIFIED_COLLECTION,
)


sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data/processed")


TEST_QUERIES = [
    {
        "name": "English prose",
        "query": (
            "Why was the young seagull "
            "afraid to fly?"
        ),
        "subject": "english",
        "medium": "english",
    },
    {
        "name": "Tamil poetry",
        "query": "அன்னை மொழியின் சிறப்புகள் யாவை?",
        "subject": "tamil",
        "medium": "tamil",
    },
    {
        "name": "Tamil mathematics",
        "query": "கார்டீசியன் பெருக்கல் என்றால் என்ன?",
        "subject": "mathematics",
        "medium": "tamil",
    },
    {
        "name": "Cross-language mathematics",
        "query": (
            "Explain Cartesian product "
            "of two sets."
        ),
        "subject": "mathematics",
        "medium": "tamil",
    },
    {
        "name": "Tanglish query",
        "query": (
            "seagull yen parakka bayapattathu?"
        ),
        "subject": "english",
        "medium": "english",
    },
    {
        "name": "Unfiltered retrieval",
        "query": "What is a relation in mathematics?",
        "subject": None,
        "medium": None,
    },
    {
        "name": "Out-of-scope diagnostic",
        "query": "How to repair a car engine?",
        "subject": None,
        "medium": None,
    },
]


def print_result(response):

    print(
        "Dense candidates:",
        response["dense_candidates"],
    )

    print(
        "Sparse candidates:",
        response["sparse_candidates"],
    )

    print(
        "Fused candidates:",
        response["fused_candidates"],
    )

    print(
        "Latency:",
        response["latency"]["total_seconds"],
        "seconds",
    )

    for rank, result in enumerate(
        response["results"],
        start=1,
    ):

        payload = result["payload"]

        print("\nRank:", rank)

        print(
            "Subject:",
            payload.get("subject"),
        )

        print(
            "PDF page:",
            payload.get("pdf_page"),
        )

        print(
            "Printed page:",
            payload.get("printed_page"),
        )

        print(
            "RRF score:",
            round(result["rrf_score"], 6),
        )

        print(
            "Dense rank:",
            result["dense_rank"],
        )

        print(
            "Sparse rank:",
            result["sparse_rank"],
        )

        print(
            "Sources:",
            result["retrieval_sources"],
        )

        print(
            "Verified:",
            payload.get("accuracy_verified"),
        )

        print(
            "Text:",
            payload["text"][:250],
        )


def validate_filters(response):

    filters = response["filters"]

    for result in response["results"]:

        payload = result["payload"]

        for field in [
            "subject",
            "medium",
            "chapter",
        ]:

            expected = filters.get(field)

            if expected is not None:

                assert payload.get(field) == expected, (
                    f"Metadata filter failed: {field}"
                )

        if filters["verified_only"]:

            assert (
                payload.get("accuracy_verified")
                is True
            ), "Unverified result returned"


def main():

    print("=" * 65)
    print("CURRICULUM RAG - HYBRID RETRIEVAL TEST")
    print("=" * 65)

    print("\nTOKENIZER TEST")

    sample = (
        "கணங்கள் A × B = Cartesian Product"
    )

    print("Input:", sample)
    print("Tokens:", tokenize(sample))

    report = []

    for test in TEST_QUERIES:

        print("\n" + "=" * 65)

        print("TEST:", test["name"])

        print("Query:", test["query"])

        response = hybrid_search(
            query=test["query"],
            collection_name=DEVELOPMENT_COLLECTION,
            subject=test["subject"],
            medium=test["medium"],
            verified_only=False,
            candidate_k=10,
            top_k=3,
        )

        validate_filters(response)

        print_result(response)

        report.append({
            "test_name": test["name"],
            "filter_validation": "passed",
            **response,
        })

    print("\n" + "=" * 65)
    print("VERIFIED-ONLY RETRIEVAL TEST")
    print("=" * 65)

    verified_response = hybrid_search(
        query="Why was the seagull afraid?",
        collection_name=VERIFIED_COLLECTION,
        subject="english",
        verified_only=True,
        candidate_k=10,
        top_k=3,
    )

    validate_filters(verified_response)

    print_result(verified_response)

    report.append({
        "test_name": "Verified English retrieval",
        "filter_validation": "passed",
        **verified_response,
    })

    empty_response = hybrid_search(
        query="கார்டீசியன் பெருக்கல் என்றால் என்ன?",
        collection_name=VERIFIED_COLLECTION,
        subject="mathematics",
        verified_only=True,
        candidate_k=10,
        top_k=3,
    )

    assert not empty_response["results"], (
        "Unexpected verified mathematics content"
    )

    print(
        "\nVerified mathematics results:",
        empty_response["returned_results"],
    )

    report.append({
        "test_name": "Verified mathematics isolation",
        "filter_validation": "passed",
        **empty_response,
    })

    output_path = (
        DATA_DIR / "hybrid_retrieval_report.json"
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
    print("HYBRID RETRIEVAL TEST COMPLETED")
    print("=" * 65)

    print("Total tests:", len(report))
    print("Metadata filter checks: PASSED")
    print("Verified isolation check: PASSED")
    print("Report saved:", output_path)


if __name__ == "__main__":
    main()
