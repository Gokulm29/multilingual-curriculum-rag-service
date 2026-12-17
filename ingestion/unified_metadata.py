
import json
import hashlib
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "unified_pages.json"

REPORT_PATH = PROCESSED_DIR / "unified_metadata_report.json"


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


def generate_page_id(source, pdf_page):

    value = f"{source}:{pdf_page}"

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:24]


def load_unified_dataset(
    verified_only=False,
    input_path=INPUT_PATH,
):

    input_path = Path(input_path)

    records = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    pages = []

    seen = set()

    for record in records:

        page = dict(record)

        subject = page["subject"]

        if subject not in SUBJECT_METADATA:
            raise ValueError(
                f"Unknown subject: {subject}"
            )

        source = page["source"]

        pdf_page = page["pdf_page"]

        key = (source, pdf_page)

        if key in seen:
            raise ValueError(
                f"Duplicate page: {key}"
            )

        seen.add(key)

        page.update(
            SUBJECT_METADATA[subject]
        )

        page["page_id"] = generate_page_id(
            source,
            pdf_page,
        )

        page["text"] = page.get(
            "text", ""
        )

        page["chapter"] = page.get("chapter")

        page["section"] = page.get("section")

        page["content_type"] = (
            page.get("content_type")
            or "unknown"
        )

        printed_page = page.get(
            "printed_page"
        )

        valid_printed_page = (
            type(printed_page) is int
            and printed_page > 0
        )

        page["page_number"] = (
            printed_page
            if valid_printed_page
            else None
        )

        page["printed_page"] = (
            page["page_number"]
        )

        errors = (
            page.get("validation") or {}
        ).get("errors", [])

        development_allowed = (
            page.get(
                "development_index_allowed"
            ) is True
            and bool(page["text"].strip())
            and not errors
        )

        verified_allowed = (
            development_allowed
            and page.get(
                "accuracy_verified"
            ) is True
            and page.get(
                "ready_for_indexing"
            ) is True
            and page.get(
                "metadata_verified"
            ) is True
            and page.get(
                "quality_tier"
            ) == "source_reviewed"
            and valid_printed_page
            and bool(page["chapter"])
        )

        if (
            page.get("accuracy_verified") is True
            and not verified_allowed
        ):
            raise ValueError(
                f"Invalid reviewed metadata: {key}"
            )

        page["accuracy_verified"] = (
            verified_allowed
        )

        page["ready_for_indexing"] = (
            verified_allowed
        )

        page["development_index_allowed"] = (
            development_allowed
        )

        if verified_only:

            if not verified_allowed:
                continue

        elif not development_allowed:

            continue

        pages.append(page)

    return pages


def main():

    development_pages = load_unified_dataset(
        verified_only=False
    )

    verified_pages = load_unified_dataset(
        verified_only=True
    )

    development_ids = {
        page["page_id"]
        for page in development_pages
    }

    verified_ids = {
        page["page_id"]
        for page in verified_pages
    }

    assert verified_ids.issubset(
        development_ids
    )

    assert len(development_ids) == len(
        development_pages
    )

    assert all(
        page["accuracy_verified"]
        and page["ready_for_indexing"]
        for page in verified_pages
    )

    report = {
        "status": "success",

        "development_pages": len(
            development_pages
        ),

        "verified_pages": len(
            verified_pages
        ),

        "development_only_pages": len(
            development_ids - verified_ids
        ),

        "development_subjects": dict(
            Counter(
                page["subject"]
                for page in development_pages
            )
        ),

        "verified_subjects": dict(
            Counter(
                page["subject"]
                for page in verified_pages
            )
        ),

        "printed_page_available": sum(
            page["printed_page"] is not None
            for page in development_pages
        ),

        "chapter_available": sum(
            bool(page["chapter"])
            for page in development_pages
        ),

        "content_types": dict(
            Counter(
                page["content_type"]
                for page in development_pages
            )
        ),

        "verified_metadata_check": "passed",

        "duplicate_page_check": "passed",

        "verified_subset_check": "passed",
    }

    output = json.dumps(
        report,
        ensure_ascii=False,
        indent=4,
    )

    REPORT_PATH.write_text(
        output,
        encoding="utf-8",
    )

    print("=" * 65)
    print("UNIFIED METADATA AND QUALITY ROUTING")
    print("=" * 65)

    print(output)

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()
