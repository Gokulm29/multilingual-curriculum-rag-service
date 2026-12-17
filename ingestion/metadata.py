
import hashlib
import json
from pathlib import Path

from ingestion.quality_validator import validate_extraction


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CLEANED_PATH = (
    PROCESSED_DIR / "all_cleaned_pages.json"
)

REVIEWED_PATH = (
    PROCESSED_DIR / "reviewed_pages.json"
)


SUBJECT_METADATA = {
    "english": {
        "standard": 10,
        "medium": "english",
        "language": "en",
    },
    "tamil": {
        "standard": 10,
        "medium": "tamil",
        "language": "ta",
    },
    "mathematics": {
        "standard": 10,
        "medium": "tamil",
        "language": "ta",
    },
}


VALID_CONTENT_TYPES = {
    "prose",
    "poem",
    "theory",
    "worked_example",
    "exercise",
    "grammar",
    "mixed",
    "other",
}


def load_json(path: Path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def page_key(record: dict) -> tuple:

    return (
        record["source"],
        record["pdf_page"],
    )


def generate_page_id(record: dict) -> str:

    value = (
        f"{record['source']}:"
        f"{record['pdf_page']}"
    )

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:24]


def load_dataset(
    verified_only: bool = False,
) -> list[dict]:

    cleaned_pages = load_json(CLEANED_PATH)

    reviewed_pages = (
        load_json(REVIEWED_PATH)
        if REVIEWED_PATH.exists()
        else []
    )

    reviewed_lookup = {}

    for review in reviewed_pages:

        key = page_key(review)

        if key in reviewed_lookup:
            raise ValueError(
                f"Duplicate reviewed page: {key}"
            )

        reviewed_lookup[key] = review

    dataset = []

    for record in cleaned_pages:

        subject = record["subject"]

        if subject not in SUBJECT_METADATA:

            raise ValueError(
                f"Unsupported subject: {subject}"
            )

        review = reviewed_lookup.get(
            page_key(record)
        )

        page = {
            **record,
            **SUBJECT_METADATA[subject],
            "page_id": generate_page_id(record),
            "chapter": None,
            "section": None,
            "content_type": "unknown",
            "printed_page": None,
            "verification_status": "pending",
            "accuracy_verified": False,
            "ready_for_indexing": False,
        }

        if review and review.get("verified") is True:

            printed_page = review.get("printed_page")
            chapter = review.get("chapter")
            content_type = review.get("content_type")
            text = review.get("text") or ""

            valid_review = (
                review.get("subject") == subject
                and type(printed_page) is int
                and printed_page > 0
                and isinstance(chapter, str)
                and bool(chapter.strip())
                and content_type in VALID_CONTENT_TYPES
                and bool(text.strip())
            )

            if valid_review:

                page.update({
                    "text": text,
                    "printed_page": printed_page,
                    "chapter": chapter.strip(),
                    "section": review.get("section"),
                    "content_type": content_type,
                })

                quality = validate_extraction(page)

                page["validation"] = quality

                if not quality["errors"]:

                    page.update({
                        "verification_status":
                            "manually_verified",
                        "accuracy_verified": True,
                        "ready_for_indexing": True,
                    })

                    page["validation"].update({
                        "requires_manual_review": False,
                        "accuracy_verified": True,
                        "ready_for_indexing": True,
                    })

                else:

                    page["verification_status"] = (
                        "review_failed_validation"
                    )

            else:

                page["verification_status"] = (
                    "invalid_review_metadata"
                )

        if verified_only and not page["ready_for_indexing"]:
            continue

        dataset.append(page)

    return dataset
