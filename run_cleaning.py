
import json
import sys
import time
from pathlib import Path
from collections import Counter

from ingestion.text_cleaner import clean_page


sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data/processed")

INPUT_PATH = DATA_DIR / "all_extracted_pages.json"
OUTPUT_PATH = DATA_DIR / "all_cleaned_pages.json"
REPORT_PATH = DATA_DIR / "cleaning_report.json"


def main():

    started_at = time.perf_counter()

    records = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    cleaned_records = []

    print("=" * 65)
    print("TEXT CLEANING AND CANDIDATE SELECTION")
    print("=" * 65)

    before = Counter(
        record["validation"]["status"]
        for record in records
    )

    for record in records:

        cleaned = clean_page(record)

        cleaned_records.append(cleaned)

        quality = cleaned["validation"]

        print(
            f"{cleaned['subject'].upper():12} | "
            f"Page {cleaned['pdf_page']:02} | "
            f"{cleaned['extraction_method']:20} | "
            f"{quality['status']}"
        )

    after = Counter(
        record["validation"]["status"]
        for record in cleaned_records
    )

    subject_reports = {}

    for subject in [
        "english",
        "tamil",
        "mathematics",
    ]:

        pages = [
            record
            for record in cleaned_records
            if record["subject"] == subject
        ]

        subject_reports[subject] = {
            "pages": len(pages),
            "validation": dict(
                Counter(
                    p["validation"]["status"]
                    for p in pages
                )
            ),
            "methods": dict(
                Counter(
                    p["extraction_method"]
                    for p in pages
                )
            ),
            "replacement_characters": sum(
                p["validation"]["replacement_characters"]
                for p in pages
            ),
            "private_use_characters": sum(
                p["validation"]["private_use_characters"]
                for p in pages
            ),
            "control_characters": sum(
                p["validation"]["control_characters"]
                for p in pages
            ),
        }

    summary = {
        "total_pages": len(cleaned_records),
        "before_cleaning": dict(before),
        "after_cleaning": dict(after),
        "subjects": subject_reports,
        "verified_pages": 0,
        "index_ready_pages": 0,
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    OUTPUT_PATH.write_text(
        json.dumps(
            cleaned_records,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    REPORT_PATH.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("CLEANING SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nCleaned dataset:", OUTPUT_PATH)
    print("Cleaning report:", REPORT_PATH)


if __name__ == "__main__":
    main()
