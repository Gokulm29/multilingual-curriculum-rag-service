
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

    pages = load_dataset(verified_only=False)
    chunks = chunk_dataset(pages)
    report = summarize_chunks(chunks)
    if not chunks or report["empty_chunks"] or report["unique_chunk_ids"] != len(chunks):
        raise ValueError("Invalid chunk dataset")
    report["total_pages"] = len(pages)
    report["verified_pages"] = sum(p.get("accuracy_verified") is True for p in pages)
    report["processing_time_seconds"] = round(time.perf_counter() - started_at, 3)
    save_json("curriculum_chunks.json", chunks)
    save_json("chunking_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=4))


if __name__ == "__main__":
    main()
