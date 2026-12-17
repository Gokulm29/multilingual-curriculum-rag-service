
import json
import sys
import time
from pathlib import Path

from retrieval.reranker import (
    get_reranker,
    is_noise_chunk,
)

from retrieval.retrieval_pipeline import (
    retrieve_context,
)


sys.stdout.reconfigure(
    encoding="utf-8"
)


DATA_DIR = Path("data/processed")


TEST_CASES = [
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
        "query": (
            "அன்னை மொழியின் சிறப்புகள் யாவை?"
        ),
        "subject": "tamil",
        "medium": "tamil",
    },
    {
        "name": "Tamil mathematics",
        "query": (
            "கார்டீசியன் பெருக்கல் என்றால் என்ன?"
        ),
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
        "name": "Tanglish",
        "query": (
            "seagull yen parakka bayapattathu?"
        ),
        "subject": "english",
        "medium": "english",
    },
    {
        "name": "Out-of-scope diagnostic",
        "query": "How to repair a car engine?",
        "subject": None,
        "medium": None,
    },
]


def print_response(response):

    print(
        "Hybrid candidates:",
        response["hybrid_candidates"],
    )

    print(
        "Reranked candidates:",
        response["reranked_candidates"],
    )

    print(
        "Removed noise:",
        response["removed_noise"],
    )

    print(
        "Parent contexts:",
        response["returned_contexts"],
    )

    print(
        "Latency:",
        response["latency"],
    )

    for rank, context in enumerate(
        response["contexts"],
        start=1,
    ):

        metadata = context["metadata"]

        print("\nRank:", rank)

        print(
            "Subject:",
            metadata["subject"],
        )

        print(
            "PDF page:",
            metadata["pdf_page"],
        )

        print(
            "Printed page:",
            metadata["printed_page"],
        )

        print(
            "Reranker score:",
            round(
                context["reranker_score"],
                6,
            ),
        )

        print(
            "RRF score:",
            round(
                context["rrf_score"],
                6,
            ),
        )

        print(
            "Verified:",
            metadata["accuracy_verified"],
        )

        print(
            "Matched text:",
            context["matched_text"][:200],
        )

        print(
            "Full parent characters:",
            len(context["text"]),
        )


def validate_response(response):

    contexts = response["contexts"]

    parent_ids = [
        context["parent_id"]
        for context in contexts
    ]

    assert len(parent_ids) == len(
        set(parent_ids)
    ), "Duplicate parent contexts"

    for context in contexts:

        metadata = context["metadata"]

        assert not is_noise_chunk(
            context["text"]
        ), "Noise context returned"

        for field in [
            "subject",
            "medium",
            "chapter",
        ]:

            expected = response["filters"].get(
                field
            )

            if expected is not None:

                assert metadata[field] == expected

        if response["verified_only"]:

            assert (
                metadata["accuracy_verified"]
                is True
            ), "Unverified context returned"


def main():

    print("=" * 65)
    print("MULTILINGUAL CROSS-ENCODER RERANKING")
    print("=" * 65)

    started_at = time.perf_counter()

    get_reranker()

    print("\nReranker loading: SUCCESS")

    print(
        "Loading time:",
        round(
            time.perf_counter() - started_at,
            3,
        ),
        "seconds",
    )

    footer = (
        "10th English_Unit_1.indd   2\n"
        "28-11-2022   18:18:42"
    )

    assert is_noise_chunk(footer)

    assert not is_noise_chunk(
        "The young seagull was afraid to fly."
    )

    print("Footer filtering: PASSED")

    report = []

    for test in TEST_CASES:

        print("\n" + "=" * 65)
        print("TEST:", test["name"])
        print("Query:", test["query"])

        response = retrieve_context(
            query=test["query"],
            subject=test["subject"],
            medium=test["medium"],
            verified_only=False,
            candidate_k=10,
            top_k=4,
        )

        validate_response(response)

        print_response(response)

        report.append({
            "test_name": test["name"],
            **response,
        })

    print("\n" + "=" * 65)
    print("VERIFIED RETRIEVAL TEST")
    print("=" * 65)

    verified_response = retrieve_context(
        query=(
            "Why was the young seagull "
            "afraid to fly?"
        ),
        subject="english",
        verified_only=True,
        candidate_k=10,
        top_k=4,
    )

    validate_response(
        verified_response
    )

    assert verified_response["contexts"], (
        "Expected verified English context"
    )

    print_response(
        verified_response
    )

    report.append({
        "test_name": "Verified English",
        **verified_response,
    })

    math_response = retrieve_context(
        query=(
            "கார்டீசியன் பெருக்கல் என்றால் என்ன?"
        ),
        subject="mathematics",
        verified_only=True,
    )

    validate_response(math_response)
    assert math_response["contexts"], "Expected reviewed mathematics context"

    report.append({
        "test_name": "Reviewed maths filter",
        **math_response,
    })

    output_path = (
        DATA_DIR / "reranking_report.json"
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
    print("RERANKING TEST COMPLETED")
    print("=" * 65)

    print("Total tests:", len(report))
    print("Footer filtering: PASSED")
    print("Parent deduplication: PASSED")
    print("Metadata filtering: PASSED")
    print("Verified isolation: PASSED")
    print("Report saved:", output_path)


if __name__ == "__main__":
    main()
