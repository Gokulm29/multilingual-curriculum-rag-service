
import os
import json
import logging
import time

from qdrant_client import models

from initialize_ingestion import (
    calculate_source_hashes,
    MANIFEST_PATH,
)

from retrieval.vector_store import (
    get_qdrant_client,
    create_collection,
    get_collection_count,
    CURRICULUM_COLLECTION,
)

from api.ingestion_service import (
    run_ingestion_service,
    get_alias_mapping,
    PROCESSED_DIR,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("curriculum.bootstrap")


def wait_for_qdrant(timeout=120):

    client = get_qdrant_client()
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        try:
            client.get_collections()
            logger.info("Qdrant connection ready")
            return client

        except Exception:
            logger.info("Waiting for Qdrant...")
            time.sleep(3)

    raise RuntimeError("Qdrant startup timeout")


def validate_inputs():

    reviews_path = (
        PROCESSED_DIR / "reviewed_pages.json"
    )

    if not reviews_path.is_file():
        raise FileNotFoundError(
            "Missing reviewed_pages.json"
        )

    reviews = json.loads(
        reviews_path.read_text(
            encoding="utf-8-sig"
        )
    )

    if not isinstance(reviews, list):
        raise ValueError("Invalid reviewed dataset")

    verified = [
        item for item in reviews
        if item.get("verified") is True
    ]

    if not verified:
        raise ValueError("No verified pages available")

    keys = {
        (item["source"], item["pdf_page"])
        for item in verified
    }

    if len(keys) != len(verified):
        raise ValueError("Duplicate verified reviews")

    actual = calculate_source_hashes()

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            "Missing source_manifest.json. "
            "Supply the original reviewed PDF manifest."
        )

    expected = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if actual != expected:
        raise ValueError("Source fingerprint mismatch")

    for item in verified:
        if item["source"] not in actual:
            raise ValueError(
                "Review references an unknown PDF"
            )

    logger.info(
        "Input validation passed | PDFs=%s | reviews=%s",
        len(actual),
        len(verified),
    )


def initialize_aliases(client):
    aliases = get_alias_mapping()
    alias = CURRICULUM_COLLECTION
    if alias in aliases:
        logger.info("Preserving existing alias: %s", alias)
        return
    if client.collection_exists(alias):
        raise RuntimeError(f"Collection name conflicts with alias: {alias}")

    # Reuse the existing full dataset without copying or re-embedding vectors.
    legacy_alias = os.getenv("QDRANT_DEVELOPMENT_COLLECTION", "curriculum_development_active")
    target = aliases.get(legacy_alias)
    if target and get_collection_count(target) > 0:
        logger.info("Reusing existing full dataset: %s", target)
    else:
        target = "curriculum_bootstrap_data"
        create_collection(target)
        if get_collection_count(target) != 0:
            raise RuntimeError("Bootstrap collection is not empty")
    client.update_collection_aliases(change_aliases_operations=[
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=target, alias_name=alias))
    ])
    if get_alias_mapping().get(alias) != target:
        raise RuntimeError("Alias initialization failed")


def main():

    started_at = time.perf_counter()

    validate_inputs()

    client = wait_for_qdrant()

    initialize_aliases(client)

    total_count = get_collection_count(CURRICULUM_COLLECTION)
    if total_count > 0:
        result = {"status": "already_initialized", "total_vectors": total_count}
    else:

        logger.info("Starting initial ingestion")

        result = run_ingestion_service()

    result["bootstrap_seconds"] = round(
        time.perf_counter() - started_at,
        4,
    )

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
