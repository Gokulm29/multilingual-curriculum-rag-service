
import json
import sys
import time
from pathlib import Path
from collections import Counter

from retrieval.token_chunker import (
    create_embedding_chunks,
)

from retrieval.embedding_model import (
    MAX_SEQUENCE_LENGTH,
)


sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data/processed")


def load_json(filename):

    return json.loads(
        (DATA_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


def save_json(filename, data):

    path = DATA_DIR / filename

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    return path


def summarize(parents, children):

    tokens = [
        child["token_count"]
        for child in children
    ]

    return {
        "original_parent_chunks": len(parents),
        "embedding_chunks": len(children),
        "split_parent_chunks": len({
            child["parent_id"]
            for child in children
            if child["is_split"]
        }),
        "subject_distribution": dict(
            Counter(
                child["metadata"]["subject"]
                for child in children
            )
        ),
        "minimum_tokens": min(tokens, default=0),
        "maximum_tokens": max(tokens, default=0),
        "average_tokens": (
            round(sum(tokens) / len(tokens), 2)
            if tokens else 0
        ),
        "exceeds_token_limit": sum(
            token > MAX_SEQUENCE_LENGTH
            for token in tokens
        ),
        "unique_chunk_ids": len({
            child["chunk_id"]
            for child in children
        }),
        "empty_chunks": sum(
            not child["text"].strip()
            for child in children
        ),
    }


def validate(parents, children):

    parent_lookup = {
        parent["chunk_id"]: parent["text"]
        for parent in parents
    }

    ids = set()

    for child in children:

        if child["chunk_id"] in ids:
            raise ValueError("Duplicate child ID")

        ids.add(child["chunk_id"])

        if not child["text"].strip():
            raise ValueError("Empty child chunk")

        if child["token_count"] > MAX_SEQUENCE_LENGTH:
            raise ValueError("Token limit exceeded")

        if (
            child["parent_text"]
            != parent_lookup[child["parent_id"]]
        ):
            raise ValueError("Parent content modified")

    if {
        child["parent_id"]
        for child in children
    } != set(parent_lookup):

        raise ValueError("Missing parent chunks")


def main():

    started_at = time.perf_counter()

    print("=" * 65)
    print("TOKEN-AWARE PARENT-CHILD CHUNKING")
    print("=" * 65)

    development_parents = load_json(
        "development_chunks.json"
    )

    verified_parents = load_json(
        "verified_chunks.json"
    )

    development_children = create_embedding_chunks(
        development_parents
    )

    verified_children = create_embedding_chunks(
        verified_parents
    )

    validate(
        development_parents,
        development_children,
    )

    validate(
        verified_parents,
        verified_children,
    )

    report = {
        "development_dataset": summarize(
            development_parents,
            development_children,
        ),
        "verified_dataset": summarize(
            verified_parents,
            verified_children,
        ),
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    save_json(
        "development_embedding_chunks.json",
        development_children,
    )

    save_json(
        "verified_embedding_chunks.json",
        verified_children,
    )

    save_json(
        "token_chunking_report.json",
        report,
    )

    print("\nTOKEN CHUNKING SUMMARY")

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nOutput files saved successfully.")


if __name__ == "__main__":
    main()
