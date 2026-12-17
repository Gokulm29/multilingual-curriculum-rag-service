
import json
import sys
from collections import Counter

from ingestion.unified_metadata import load_unified_dataset as load_dataset


sys.stdout.reconfigure(encoding="utf-8")


def main():

    print("=" * 60)
    print("DATASET METADATA TEST")
    print("=" * 60)

    development_pages = load_dataset(
        verified_only=False
    )

    verified_pages = load_dataset(
        verified_only=True
    )

    print(
        "\nFull curriculum dataset:",
        len(development_pages),
    )

    print(
        "Reviewed subset:",
        len(verified_pages),
    )

    print(
        "Indexed pages not manually verified:",
        len(development_pages) - len(verified_pages),
    )

    print("\nSubject distribution:")

    print(
        dict(
            Counter(
                page["subject"]
                for page in development_pages
            )
        )
    )

    print("\nVerification status:")

    print(
        dict(
            Counter(
                page["verification_status"]
                for page in development_pages
            )
        )
    )

    assert development_pages, "Empty curriculum dataset"
    assert verified_pages, "Missing reviewed pages"
    assert all(page.get("accuracy_verified") is True for page in verified_pages)
    assert {page["page_id"] for page in verified_pages}.issubset(
        {page["page_id"] for page in development_pages}
    )

    if verified_pages:

        page = verified_pages[0]

        metadata = {
            "page_id": page["page_id"],
            "subject": page["subject"],
            "standard": page["standard"],
            "medium": page["medium"],
            "language": page["language"],
            "chapter": page["chapter"],
            "section": page["section"],
            "pdf_page": page["pdf_page"],
            "printed_page": page["printed_page"],
            "content_type": page["content_type"],
            "verification_status":
                page["verification_status"],
            "ready_for_indexing":
                page["ready_for_indexing"],
        }

        print("\nVerified page metadata:")

        print(
            json.dumps(
                metadata,
                ensure_ascii=False,
                indent=4,
            )
        )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
