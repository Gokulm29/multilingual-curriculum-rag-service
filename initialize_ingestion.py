
import hashlib
import json
from pathlib import Path

from qdrant_client import models

from ingestion.pipeline import SUBJECTS, DATA_DIR
from retrieval.vector_store import get_qdrant_client


BASE_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = (
    BASE_DIR / "data" / "processed"
    / "source_manifest.json"
)


def calculate_source_hashes():

    hashes = {}

    for subject, pattern in SUBJECTS.items():

        matches = sorted(DATA_DIR.glob(pattern))

        if len(matches) != 1:
            raise ValueError(
                f"Expected one PDF for {subject}"
            )

        path = matches[0]

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(block)

        hashes[path.name] = digest.hexdigest()

    return hashes


def main():

    client = get_qdrant_client()

    sources = calculate_source_hashes()

    if MANIFEST_PATH.exists():

        existing = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        if existing != sources:
            raise RuntimeError(
                "Source PDFs have changed. "
                "Manual review is required."
            )

    else:

        confirmation = input(
            "Confirm these are the original PDFs "
            "used for manual review (yes/no): "
        )

        if confirmation.strip().lower() != "yes":
            raise RuntimeError(
                "Source confirmation required"
            )

    mapping = {
        "curriculum_development_active":
            "curriculum_development",

        "curriculum_verified_active":
            "curriculum_verified",
    }

    existing_aliases = {
        item.alias_name
        for item in client.get_aliases().aliases
    }

    operations = []

    for alias, collection in mapping.items():

        if alias in existing_aliases:
            continue

        if not client.collection_exists(collection):
            raise RuntimeError(
                f"Collection missing: {collection}"
            )

        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=collection,
                    alias_name=alias,
                )
            )
        )

    if operations:

        client.update_collection_aliases(
            change_aliases_operations=operations
        )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_PATH.write_text(
        json.dumps(sources, indent=4),
        encoding="utf-8",
    )

    print("Source fingerprints saved.")
    print("Qdrant aliases ready.")

    for item in client.get_aliases().aliases:

        print(
            item.alias_name,
            "->",
            item.collection_name,
        )


if __name__ == "__main__":
    main()
