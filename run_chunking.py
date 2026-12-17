
import json
import sys
import time
from pathlib import Path
from collections import Counter

from ingestion.metadata import load_dataset
from ingestion.chunker import chunk_dataset


sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = Path("data/processed")


def save_json(filename: str, data):

    path = OUTPUT_DIR / filename

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    return path


def summarize_chunks(chunks: list[dict]) -> dict:

    lengths = [
        chunk["character_count"]
        for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),
        "subject_distribution": dict(
            Counter(
                chunk["metadata"]["subject"]
                for chunk in chunks
            )
        ),
        "chunking_strategies": dict(
            Counter(
                chunk["chunking_strategy"]
                for chunk in chunks
            )
        ),
        "verification_status": dict(
            Counter(
                chunk["metadata"][
                    "verification_status"
                ]
                for chunk in chunks
            )
        ),
        "minimum_chunk_size": (
            min(lengths) if lengths else 0
        ),
        "maximum_chunk_size": (
            max(lengths) if lengths else 0
        ),
        "average_chunk_size": (
            round(
                sum(lengths) / len(lengths),
                2,
            )
            if lengths else 0
        ),
        "oversized_chunks": sum(
            chunk["oversized"]
            for chunk in chunks
        ),
        "unique_chunk_ids": len({
            chunk["chunk_id"]
            for chunk in chunks
        }),
        "empty_chunks": sum(
            not chunk["text"].strip()
            for chunk in chunks
        ),
    }


def main():

    started_at = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("CURRICULUM RAG - SEMANTIC CHUNKING")
    print("=" * 65)

    development_pages = load_dataset(
        verified_only=False
    )

    verified_pages = load_dataset(
        verified_only=True
    )

    development_chunks = chunk_dataset(
        development_pages
    )

    verified_chunks = chunk_dataset(
        verified_pages
    )

    development_report = summarize_chunks(
        development_chunks
    )

    verified_report = summarize_chunks(
        verified_chunks
    )

    for report in [
        development_report,
        verified_report,
    ]:

        if (
            report["unique_chunk_ids"]
            != report["total_chunks"]
        ):
            raise ValueError(
                "Duplicate chunk IDs detected"
            )

        if report["empty_chunks"]:
            raise ValueError(
                "Empty chunks detected"
            )

    if any(
        not chunk["metadata"]["ready_for_indexing"]
        for chunk in verified_chunks
    ):
        raise ValueError(
            "Unverified chunk in verified dataset"
        )

    development_path = save_json(
        "development_chunks.json",
        development_chunks,
    )

    verified_path = save_json(
        "verified_chunks.json",
        verified_chunks,
    )

    report = {
        "development_pages": len(
            development_pages
        ),
        "verified_pages": len(
            verified_pages
        ),
        "development_dataset": development_report,
        "verified_dataset": verified_report,
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    report_path = save_json(
        "chunking_report.json",
        report,
    )

    print("\nCHUNKING SUMMARY")

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    if development_chunks:

        sample = development_chunks[0]

        print("\n" + "=" * 65)
        print("SAMPLE CHUNK")
        print("=" * 65)

        print(
            json.dumps(
                sample,
                ensure_ascii=False,
                indent=4,
            )
        )

    print("\nDevelopment chunks:", development_path)
    print("Verified chunks:", verified_path)
    print("Chunking report:", report_path)


if __name__ == "__main__":
    main()
