
import logging
import sys

from ingestion.pipeline import run_ingestion


sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | %(message)s"
    ),
    handlers=[
        logging.StreamHandler(sys.stdout)
    ],
)


def main():

    print("=" * 70)
    print("MULTILINGUAL CURRICULUM RAG")
    print("FULL DATASET INGESTION")
    print("=" * 70)

    summary = run_ingestion()

    print("\n" + "=" * 70)
    print("INGESTION SUMMARY")
    print("=" * 70)

    for document in summary["documents"]:

        print(
            "\nSubject:",
            document["subject"].upper(),
        )

        print(
            "Total pages:",
            document["total_pages"],
        )

        print(
            "Extracted pages:",
            document["extracted_pages"],
        )

        print(
            "Failed pages:",
            document["failed_pages"],
        )

        print(
            "Validation:",
            document["validation_summary"],
        )

        print(
            "Processing time:",
            document["processing_time_seconds"],
            "seconds",
        )

    print("\n" + "=" * 70)

    print(
        "Processed documents:",
        summary["processed_documents"],
    )

    print(
        "Total pages:",
        summary["total_pages"],
    )

    print(
        "Extracted pages:",
        summary["extracted_pages"],
    )

    print(
        "Failed pages:",
        summary["failed_pages"],
    )

    print(
        "Validation summary:",
        summary["validation_summary"],
    )

    print(
        "Verified pages:",
        summary["verified_pages"],
    )

    print(
        "Index-ready pages:",
        summary["index_ready_pages"],
    )

    print(
        "Document errors:",
        summary["document_errors"],
    )

    print(
        "Total processing time:",
        summary["processing_time_seconds"],
        "seconds",
    )

    print("=" * 70)

    print(
        "Report: data/processed/ingestion_report.json"
    )

    if (
        summary["document_errors"]
        or summary["failed_pages"]
        or summary["extracted_pages"] != 47
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
