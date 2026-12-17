
import json
import time

from pathlib import Path
from collections import Counter

from ingestion.unified_metadata import (
    load_unified_dataset,
)

from ingestion.chunker import chunk_dataset

from retrieval.token_chunker import (
    create_embedding_chunks,
)

from retrieval.embedding_model import count_tokens


BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"


def save_json(filename, data):

    path = PROCESSED_DIR / filename

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def validate_chunks(
    parents,
    children,
    verified_only=False,
):

    if not parents or not children:
        raise RuntimeError("Empty chunk dataset")

    parent_ids = {
        chunk["chunk_id"]
        for chunk in parents
    }

    child_ids = {
        chunk["chunk_id"]
        for chunk in children
    }

    if len(parent_ids) != len(parents):
        raise RuntimeError("Duplicate parent IDs")

    if len(child_ids) != len(children):
        raise RuntimeError("Duplicate child IDs")

    covered_parents = set()

    parent_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in parents
    }

    for child in children:

        parent_id = child["parent_id"]

        if parent_id not in parent_ids:
            raise RuntimeError("Invalid parent reference")

        covered_parents.add(parent_id)

        if not child["text"].strip():
            raise RuntimeError("Empty child text")

        token_count = count_tokens(child["text"])

        if token_count > 512:
            raise RuntimeError(
                f"Token limit exceeded: {token_count}"
            )

        parent = parent_lookup[parent_id]

        if child["parent_text"] != parent["text"]:
            raise RuntimeError("Parent context changed")

        metadata = child["metadata"]

        if verified_only:

            if metadata.get("accuracy_verified") is not True:
                raise RuntimeError(
                    "Unverified chunk in verified dataset"
                )

            if metadata.get("ready_for_indexing") is not True:
                raise RuntimeError(
                    "Chunk not eligible for verified indexing"
                )

            if not metadata.get("chapter"):
                raise RuntimeError("Missing chapter")

            printed_page = metadata.get("printed_page")

            if type(printed_page) is not int or printed_page <= 0:
                raise RuntimeError("Invalid printed page")

    if covered_parents != parent_ids:
        raise RuntimeError("Parent coverage incomplete")

    return {
        "parent_chunks": len(parents),

        "embedding_chunks": len(children),

        "maximum_tokens": max(
            count_tokens(child["text"])
            for child in children
        ),

        "parent_coverage": "100%",

        "duplicate_ids": 0,

        "token_limit_violations": 0,

        "subjects": dict(
            Counter(
                child["metadata"]["subject"]
                for child in children
            )
        ),

        "validation": "passed",
    }


def main():

    started_at = time.perf_counter()

    print("=" * 70)
    print("UNIFIED SEMANTIC AND TOKEN-AWARE CHUNKING")
    print("=" * 70)

    development_pages = load_unified_dataset(
        verified_only=False
    )

    verified_pages = load_unified_dataset(
        verified_only=True
    )

    print("Development pages:", len(development_pages))
    print("Verified pages:", len(verified_pages))

    print("\nCreating semantic parent chunks...")

    development_parents = chunk_dataset(
        development_pages
    )

    verified_parents = chunk_dataset(
        verified_pages
    )

    print("\nCreating token-aware embedding chunks...")

    development_children = create_embedding_chunks(
        development_parents
    )

    verified_children = create_embedding_chunks(
        verified_parents
    )

    print("\nValidating development chunks...")

    development_report = validate_chunks(
        development_parents,
        development_children,
    )

    print("Validating verified chunks...")

    verified_report = validate_chunks(
        verified_parents,
        verified_children,
        verified_only=True,
    )

    development_ids = {
        chunk["chunk_id"]
        for chunk in development_children
    }

    verified_ids = {
        chunk["chunk_id"]
        for chunk in verified_children
    }

    if not verified_ids.issubset(development_ids):
        raise RuntimeError(
            "Verified chunks are not a development subset"
        )

    save_json(
        "unified_development_chunks.json",
        development_parents,
    )

    save_json(
        "unified_verified_chunks.json",
        verified_parents,
    )

    save_json(
        "unified_development_embedding_chunks.json",
        development_children,
    )

    save_json(
        "unified_verified_embedding_chunks.json",
        verified_children,
    )

    report = {
        "status": "success",

        "development_pages": len(development_pages),

        "verified_pages": len(verified_pages),

        "development": development_report,

        "verified": verified_report,

        "verified_subset_check": "passed",

        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    save_json(
        "unified_chunking_report.json",
        report,
    )

    print("\n" + "=" * 70)
    print("UNIFIED CHUNKING SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
