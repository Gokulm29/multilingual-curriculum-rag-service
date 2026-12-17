
import json
import logging
import time
from pathlib import Path
from collections import Counter

from ingestion.pdf_parser import (
    get_pdf_info,
    extract_subject_page,
)

from ingestion.quality_validator import (
    validate_extraction,
)


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


SUBJECTS = {
    "english": "Class_10_English_*.pdf",
    "tamil": "Class_10_Tamil_*.pdf",
    "mathematics": "Class_10_Mathematics_*.pdf",
}


def save_json(path: Path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def extract_document(
    pdf_path: Path,
    subject: str,
) -> dict:

    started_at = time.perf_counter()

    pdf_info = get_pdf_info(pdf_path)
    total_pages = pdf_info["total_pages"]

    records = []
    failed_pages = []

    logger.info(
        "Processing %s: %s pages",
        subject,
        total_pages,
    )

    for page_number in range(1, total_pages + 1):

        try:
            record = extract_subject_page(
                pdf_path=pdf_path,
                page_number=page_number,
                subject=subject,
            )

            quality = validate_extraction(record)

            record["validation"] = quality

            records.append(record)

            logger.info(
                "[%s] Page %s/%s | %s | %.3fs",
                subject.upper(),
                page_number,
                total_pages,
                quality["status"],
                record["processing_time_seconds"],
            )

        except Exception as error:

            failed_pages.append({
                "pdf_page": page_number,
                "error": str(error),
            })

            logger.exception(
                "Extraction failed: %s page %s",
                subject,
                page_number,
            )

        # Save progress after every page.
        save_json(
            OUTPUT_DIR / f"{subject}_extracted.json",
            records,
        )

    validation_counts = Counter(
        record["validation"]["status"]
        for record in records
    )

    summary = {
        "subject": subject,
        "source": pdf_path.name,
        "total_pages": total_pages,
        "extracted_pages": len(records),
        "failed_pages": len(failed_pages),
        "failed_page_details": failed_pages,
        "validation_summary": dict(validation_counts),
        "total_characters": sum(
            len(record["text"])
            for record in records
        ),
        "verified_pages": 0,
        "index_ready_pages": 0,
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    return {
        "records": records,
        "summary": summary,
    }


def run_ingestion() -> dict:

    started_at = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_records = []
    document_summaries = []
    document_errors = []

    for subject, pattern in SUBJECTS.items():

        matches = sorted(DATA_DIR.glob(pattern))

        if len(matches) != 1:

            message = (
                f"Expected one PDF for {subject}, "
                f"found {len(matches)}"
            )

            logger.error(message)

            document_errors.append({
                "subject": subject,
                "error": message,
            })

            continue

        try:
            result = extract_document(
                pdf_path=matches[0],
                subject=subject,
            )

            all_records.extend(
                result["records"]
            )

            document_summaries.append(
                result["summary"]
            )

        except Exception as error:

            logger.exception(
                "Document extraction failed: %s",
                subject,
            )

            document_errors.append({
                "subject": subject,
                "error": str(error),
            })

    validation_counts = Counter(
        record["validation"]["status"]
        for record in all_records
    )

    total_pages = sum(
        item["total_pages"]
        for item in document_summaries
    )

    summary = {
        "expected_documents": len(SUBJECTS),
        "processed_documents": len(
            document_summaries
        ),
        "total_pages": total_pages,
        "extracted_pages": len(all_records),
        "failed_pages": sum(
            item["failed_pages"]
            for item in document_summaries
        ),
        "validation_summary": dict(
            validation_counts
        ),
        "verified_pages": 0,
        "index_ready_pages": 0,
        "document_errors": document_errors,
        "documents": document_summaries,
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
    }

    save_json(
        OUTPUT_DIR / "all_extracted_pages.json",
        all_records,
    )

    save_json(
        OUTPUT_DIR / "ingestion_report.json",
        summary,
    )

    return summary
if __name__ == "__main__":
    run_ingestion()