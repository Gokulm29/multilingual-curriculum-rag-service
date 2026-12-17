
import json
import sys
import time
from pathlib import Path

from retrieval.vector_store import (
    get_qdrant_client,
    index_chunks,
    get_collection_count,
    DEVELOPMENT_COLLECTION,
    VERIFIED_COLLECTION,
)

from retrieval.embedding_model import (
    EMBEDDING_DIMENSION,
)


sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"


def load_chunks(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    started_at = time.perf_counter()

    print("=" * 65)
    print("CURRICULUM RAG - QDRANT VECTOR INDEXING")
    print("=" * 65)

    client = get_qdrant_client()

    client.get_collections()

    print("\nQdrant connection: SUCCESS")

    development_chunks = load_chunks(
        "development_embedding_chunks.json"
    )

    verified_chunks = load_chunks(
        "verified_embedding_chunks.json"
    )

    print(
        "Development chunks:",
        len(development_chunks),
    )

    print(
        "Verified chunks:",
        len(verified_chunks),
    )

    print("\nINDEXING DEVELOPMENT COLLECTION")

    development_indexed = index_chunks(
        DEVELOPMENT_COLLECTION,
        development_chunks,
    )

    print("\nINDEXING VERIFIED COLLECTION")

    verified_indexed = index_chunks(
        VERIFIED_COLLECTION,
        verified_chunks,
    )

    development_count = get_collection_count(
        DEVELOPMENT_COLLECTION
    )

    verified_count = get_collection_count(
        VERIFIED_COLLECTION
    )

    if development_count != len(development_chunks):

        raise ValueError(
            "Development collection count mismatch"
        )

    if verified_count != len(verified_chunks):

        raise ValueError(
            "Verified collection count mismatch"
        )

    report = {
        "status": "success",
        "development_collection": {
            "name": DEVELOPMENT_COLLECTION,
            "indexed_chunks": development_indexed,
            "stored_vectors": development_count,
        },
        "verified_collection": {
            "name": VERIFIED_COLLECTION,
            "indexed_chunks": verified_indexed,
            "stored_vectors": verified_count,
        },
        "embedding_dimension": EMBEDDING_DIMENSION,
        "distance_metric": "cosine",
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    output_path = DATA_DIR / "indexing_report.json"

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("INDEXING SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReport saved:", output_path)
    print("\nVector indexing completed successfully.")


if __name__ == "__main__":
    main()
