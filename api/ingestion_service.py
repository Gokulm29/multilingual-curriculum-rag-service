
import json
import time
import uuid
import shutil
import logging
import tempfile

from pathlib import Path

from qdrant_client import models

from ingestion import pipeline, metadata
from ingestion.text_cleaner import clean_page
from ingestion.chunker import chunk_dataset

from retrieval.token_chunker import (
    create_embedding_chunks,
)

from retrieval.embedding_model import (
    MAX_SEQUENCE_LENGTH,
)

from retrieval.vector_store import (
    get_qdrant_client,
    create_collection,
    index_chunks,
    get_collection_count,
    DEVELOPMENT_COLLECTION,
    VERIFIED_COLLECTION,
)

from retrieval.sparse_retriever import (
    clear_sparse_cache,
)

from initialize_ingestion import (
    calculate_source_hashes,
    MANIFEST_PATH,
)


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"


def verify_source_integrity():

    if not MANIFEST_PATH.exists():
        raise RuntimeError(
            "Run initialize_ingestion.py first"
        )

    expected = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    actual = calculate_source_hashes()

    if expected != actual:
        raise ValueError(
            "Source PDFs changed. "
            "Manual verification is required."
        )


def validate_chunks(
    parents,
    chunks,
    verified_only=False,
):

    parent_lookup = {
        parent["chunk_id"]: parent["text"]
        for parent in parents
    }

    if len(parent_lookup) != len(parents):
        raise ValueError(
            "Duplicate parent chunk IDs"
        )

    ids = set()
    covered_parents = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id in ids:
            raise ValueError(
                "Duplicate chunk ID"
            )

        ids.add(chunk_id)

        if not chunk["text"].strip():
            raise ValueError(
                "Empty chunk detected"
            )

        if chunk["token_count"] > MAX_SEQUENCE_LENGTH:
            raise ValueError(
                "Embedding token limit exceeded"
            )

        parent_id = chunk["parent_id"]

        if (
            chunk["parent_text"]
            != parent_lookup.get(parent_id)
        ):
            raise ValueError(
                "Parent content mismatch"
            )

        covered_parents.add(parent_id)

        if verified_only:

            meta = chunk["metadata"]

            if (
                meta.get("accuracy_verified")
                is not True
                or meta.get("ready_for_indexing")
                is not True
                or not meta.get("chapter")
                or type(meta.get("printed_page"))
                is not int
                or meta["printed_page"] <= 0
            ):
                raise ValueError(
                    "Invalid verified chunk"
                )

    if covered_parents != set(parent_lookup):
        raise ValueError(
            "Missing parent chunks"
        )


def build_datasets(work_dir):

    import hashlib
    import subprocess
    import sys

    from ingestion.unified_metadata import (
        load_unified_dataset,
    )

    from run_unified_chunking import (
        validate_chunks as validate_unified_chunks,
    )

    workspace = work_dir / "workspace"

    source_dir = workspace / "data" / "raw"

    processed_dir = workspace / "data" / "processed"

    source_dir.mkdir(parents=True)

    processed_dir.mkdir(parents=True)

    expected_hashes = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    logger.info("Creating isolated PDF snapshot")

    for filename, expected in expected_hashes.items():

        original = pipeline.DATA_DIR / filename

        destination = source_dir / filename

        shutil.copy2(
            original,
            destination,
        )

        actual = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        if actual != expected:
            raise ValueError(
                f"PDF snapshot integrity failed: {filename}"
            )

    logger.info("Preparing isolated extraction workspace")

    shutil.copytree(
        BASE_DIR / "ingestion",
        workspace / "ingestion",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*.bak",
        ),
    )

    shutil.copy2(
        BASE_DIR / "run_cleaning.py",
        workspace / "run_cleaning.py",
    )

    # Copy supporting local modules if available.

    for directory_name in ("config", "utils"):

        original = BASE_DIR / directory_name

        if original.is_dir():

            shutil.copytree(
                original,
                workspace / directory_name,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    "*.bak",
                ),
            )

    original_reviews = (
        PROCESSED_DIR / "reviewed_pages.json"
    )

    snapshot_reviews = (
        processed_dir / "reviewed_pages.json"
    )

    if not original_reviews.exists():

        raise FileNotFoundError(
            "Reviewed dataset is missing"
        )

    review_snapshot = original_reviews.read_bytes()

    snapshot_reviews.write_bytes(
        review_snapshot
    )

    reviews = json.loads(
        review_snapshot.decode("utf-8-sig")
    )

    verified_review_keys = [
        (review["source"], review["pdf_page"])
        for review in reviews
        if review.get("verified") is True
    ]

    expected_verified = set(
        verified_review_keys
    )

    if len(expected_verified) != len(
        verified_review_keys
    ):

        raise ValueError(
            "Duplicate verified reviews"
        )

    if not expected_verified:

        raise ValueError(
            "No verified reviews available"
        )

    logger.info(
        "Starting unified extraction | reviewed_pages=%s",
        len(expected_verified),
    )

    extraction_started = time.perf_counter()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ingestion.unified_pipeline",
        ],
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **__import__("os").environ,
            "PYTHONUTF8": "1",
        },
        timeout=1800,
        check=False,
    )

    if result.returncode != 0:

        logger.error(
            "Unified extraction failed | stdout=%s | stderr=%s",
            result.stdout[-12000:],
            result.stderr[-12000:],
        )

        raise RuntimeError(
            "Unified automated extraction failed"
        )

    logger.info(
        "Unified extraction completed | latency=%.4fs",
        time.perf_counter() - extraction_started,
    )

    extraction_report = json.loads(
        (
            processed_dir / "ingestion_report.json"
        ).read_text(encoding="utf-8")
    )

    if (
        extraction_report["document_errors"]
        or extraction_report["failed_pages"]
        or extraction_report["processed_documents"]
        != extraction_report["expected_documents"]
        or extraction_report["extracted_pages"]
        != extraction_report["total_pages"]
    ):

        raise RuntimeError(
            "Incomplete document extraction"
        )

    unified_report = json.loads(
        (
            processed_dir
            / "unified_pipeline_report.json"
        ).read_text(encoding="utf-8")
    )

    if unified_report.get("status") != "success":

        raise RuntimeError(
            "Unified pipeline validation failed"
        )

    if unified_report["total_pages"] != (
        extraction_report["total_pages"]
    ):

        raise RuntimeError(
            "Unified page count mismatch"
        )

    if unified_report.get(
        "original_reviews_preserved"
    ) is not True:

        raise RuntimeError(
            "Review preservation check failed"
        )

    if snapshot_reviews.read_bytes() != review_snapshot:

        raise RuntimeError(
            "Review snapshot was modified"
        )

    unified_path = (
        processed_dir / "unified_pages.json"
    )

    logger.info(
        "Starting metadata and quality routing"
    )

    development_pages = load_unified_dataset(
        verified_only=False,
        input_path=unified_path,
    )

    verified_pages = load_unified_dataset(
        verified_only=True,
        input_path=unified_path,
    )

    actual_verified = {
        (page["source"], page["pdf_page"])
        for page in verified_pages
    }

    if actual_verified != expected_verified:

        raise ValueError(
            "Verified review preservation failed"
        )

    if len(development_pages) != unified_report[
        "development_index_allowed"
    ]:

        raise RuntimeError(
            "Development page count mismatch"
        )

    if len(verified_pages) != unified_report[
        "verified_index_allowed"
    ]:

        raise RuntimeError(
            "Verified page count mismatch"
        )

    logger.info(
        "Metadata routing completed | development=%s | verified=%s",
        len(development_pages),
        len(verified_pages),
    )

    logger.info("Starting semantic chunking")

    development_parents = chunk_dataset(
        development_pages
    )

    verified_parents = chunk_dataset(
        verified_pages
    )

    logger.info("Starting token-aware chunking")

    development_chunks = create_embedding_chunks(
        development_parents
    )

    verified_chunks = create_embedding_chunks(
        verified_parents
    )

    # Preserve the existing API validation.

    validate_chunks(
        development_parents,
        development_chunks,
    )

    validate_chunks(
        verified_parents,
        verified_chunks,
        verified_only=True,
    )

    # Apply the additional unified chunk checks.

    development_validation = validate_unified_chunks(
        development_parents,
        development_chunks,
    )

    verified_validation = validate_unified_chunks(
        verified_parents,
        verified_chunks,
        verified_only=True,
    )

    development_ids = {
        chunk["chunk_id"]
        for chunk in development_chunks
    }

    verified_ids = {
        chunk["chunk_id"]
        for chunk in verified_chunks
    }

    if not verified_ids.issubset(
        development_ids
    ):

        raise RuntimeError(
            "Verified chunk subset validation failed"
        )

    if not development_chunks:

        raise ValueError(
            "No development chunks"
        )

    if not verified_chunks:

        raise ValueError(
            "No verified chunks available"
        )

    if original_reviews.read_bytes() != review_snapshot:

        raise RuntimeError(
            "Reviewed dataset changed during processing"
        )

    logger.info(
        "Unified dataset ready | development_chunks=%s | verified_chunks=%s",
        len(development_chunks),
        len(verified_chunks),
    )

    pipeline.save_json(
        work_dir / "unified_build_report.json",
        {
            "status": "success",
            "extraction": unified_report,
            "development": development_validation,
            "verified": verified_validation,
            "verified_subset_check": "passed",
        },
    )

    return {
        "development_pages": development_pages,
        "verified_pages": verified_pages,
        "development_chunks": development_chunks,
        "verified_chunks": verified_chunks,
    }


def get_alias_mapping():

    client = get_qdrant_client()

    return {
        item.alias_name: item.collection_name
        for item in client.get_aliases().aliases
    }


def activate_collections(
    development_stage,
    verified_stage,
):

    client = get_qdrant_client()

    aliases = get_alias_mapping()

    mapping = {
        DEVELOPMENT_COLLECTION: development_stage,
        VERIFIED_COLLECTION: verified_stage,
    }

    operations = []

    for alias, collection in mapping.items():

        if alias not in aliases:
            raise RuntimeError(
                f"Active alias missing: {alias}"
            )

        operations.append(
            models.DeleteAliasOperation(
                delete_alias=models.DeleteAlias(
                    alias_name=alias,
                )
            )
        )

        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=collection,
                    alias_name=alias,
                )
            )
        )

    try:

        client.update_collection_aliases(
            change_aliases_operations=operations
        )

    finally:

        clear_sparse_cache()

    current_aliases = get_alias_mapping()

    for alias, collection in mapping.items():

        if current_aliases.get(alias) != collection:
            raise RuntimeError(
                "Alias activation verification failed"
            )


def cleanup_failed_collections(collections):

    client = get_qdrant_client()

    try:

        active_collections = set(
            get_alias_mapping().values()
        )

        for collection in collections:

            if collection in active_collections:
                continue

            if client.collection_exists(collection):

                client.delete_collection(
                    collection_name=collection
                )

                logger.info(
                    "Removed failed staging collection: %s",
                    collection,
                )

    except Exception:

        logger.exception(
            "Staging collection cleanup failed"
        )


def run_ingestion_service():

    started_at = time.perf_counter()

    verify_source_integrity()

    client = get_qdrant_client()
    client.get_collections()

    aliases = get_alias_mapping()

    if (
        DEVELOPMENT_COLLECTION not in aliases
        or VERIFIED_COLLECTION not in aliases
    ):
        raise RuntimeError(
            "Active Qdrant aliases are missing"
        )

    ingestion_id = uuid.uuid4().hex[:12]

    development_stage = (
        f"curriculum_dev_{ingestion_id}"
    )

    verified_stage = (
        f"curriculum_verified_{ingestion_id}"
    )

    staging_collections = [
        development_stage,
        verified_stage,
    ]

    try:

        with tempfile.TemporaryDirectory(
            prefix="curriculum_ingest_"
        ) as directory:

            work_dir = Path(directory)

            dataset = build_datasets(work_dir)

            development_chunks = dataset[
                "development_chunks"
            ]

            verified_chunks = dataset[
                "verified_chunks"
            ]

            logger.info(
                "Creating staging collections"
            )

            create_collection(development_stage)
            create_collection(verified_stage)

            index_chunks(
                development_stage,
                development_chunks,
            )

            index_chunks(
                verified_stage,
                verified_chunks,
            )

            development_count = get_collection_count(
                development_stage
            )

            verified_count = get_collection_count(
                verified_stage
            )

            if development_count != len(
                development_chunks
            ):
                raise RuntimeError(
                    "Development vector count mismatch"
                )

            if verified_count != len(
                verified_chunks
            ):
                raise RuntimeError(
                    "Verified vector count mismatch"
                )

            verified_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="accuracy_verified",
                        match=models.MatchValue(
                            value=True
                        ),
                    ),
                    models.FieldCondition(
                        key="ready_for_indexing",
                        match=models.MatchValue(
                            value=True
                        ),
                    ),
                ]
            )

            verified_valid_count = client.count(
                collection_name=verified_stage,
                count_filter=verified_filter,
                exact=True,
            ).count

            if verified_valid_count != verified_count:
                raise RuntimeError(
                    "Unverified vectors detected"
                )

            verify_source_integrity()

            activate_collections(
                development_stage,
                verified_stage,
            )

            report = {
                "status": "success",
                "ingestion_id": ingestion_id,
                "total_pages": len(
                    dataset["development_pages"]
                ),
                "verified_pages": len(
                    dataset["verified_pages"]
                ),
                "development_vectors":
                    development_count,
                "verified_vectors":
                    verified_count,
                "development_collection":
                    development_stage,
                "verified_collection":
                    verified_stage,
                "processing_time_seconds": round(
                    time.perf_counter() - started_at,
                    4,
                ),
            }

            try:

                pipeline.save_json(
                    PROCESSED_DIR
                    / "api_ingestion_report.json",
                    report,
                )

            except OSError:

                logger.exception(
                    "Index activated but report "
                    "could not be saved"
                )

            logger.info(
                "Ingestion completed | id=%s | "
                "pages=%s | latency=%s",
                ingestion_id,
                report["total_pages"],
                report["processing_time_seconds"],
            )

            return report

    except Exception:

        clear_sparse_cache()

        cleanup_failed_collections(
            staging_collections
        )

        raise
