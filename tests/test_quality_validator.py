
import json
import sys
from pathlib import Path

from ingestion.quality_validator import (
    validate_extraction,
)


sys.stdout.reconfigure(encoding="utf-8")

INPUT_PATH = Path(
    "data/processed/extraction_samples.json"
)

OUTPUT_PATH = Path(
    "data/processed/quality_report.json"
)


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    records = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    reports = []

    print("=" * 60)
    print("EXTRACTION QUALITY VALIDATION")
    print("=" * 60)

    for record in records:

        report = validate_extraction(record)

        reports.append(report)

        print("\nSubject:", report["subject"].upper())
        print("PDF page:", report["pdf_page"])
        print("Status:", report["status"])
        print("Characters:", report["character_count"])
        print("Tamil ratio:", report["tamil_ratio"])
        print(
            "Replacement characters:",
            report["replacement_characters"],
        )
        print(
            "Private-use characters:",
            report["private_use_characters"],
        )
        print("Errors:", report["errors"])
        print("Warnings:", report["warnings"])
        print(
            "Ready for indexing:",
            report["ready_for_indexing"],
        )

    OUTPUT_PATH.write_text(
        json.dumps(
            reports,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("Total validated pages:", len(reports))
    print("Report saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
