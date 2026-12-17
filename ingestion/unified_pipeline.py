
import json
import sys
import time
import subprocess

from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

REVIEWED_PATH = PROCESSED_DIR / "reviewed_pages.json"

OUTPUT_PATH = PROCESSED_DIR / "unified_pages.json"

REPORT_PATH = PROCESSED_DIR / "unified_pipeline_report.json"


STAGES = [
    (
        "PDF extraction",
        "ingestion.pipeline",
        "all_extracted_pages.json",
    ),
    (
        "Unicode cleaning",
        "run_cleaning",
        "all_cleaned_pages.json",
    ),
    (
        "Batch quality validation",
        "ingestion.batch_validator",
        "batch_validated_pages.json",
    ),
    (
        "Extraction optimization",
        "ingestion.extraction_optimizer",
        "optimized_pages.json",
    ),
    (
        "Mathematical symbol recovery",
        "ingestion.math_symbol_recovery",
        "math_symbol_recovery.json",
    ),
    (
        "Equation reconstruction",
        "ingestion.equation_reconstructor",
        "reconstructed_equations.json",
    ),
]


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def run_stage(name, module, output_file):

    started_at = time.perf_counter()

    print("\n" + "=" * 75)
    print("STAGE:", name)
    print("=" * 75, flush=True)

    output_path = PROCESSED_DIR / output_file

    previous_timestamp = (
        output_path.stat().st_mtime_ns
        if output_path.exists()
        else None
    )

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=BASE_DIR,
        check=True,
    )

    if not output_path.exists():

        raise RuntimeError(
            f"Stage output missing: {output_file}"
        )

    if (
        previous_timestamp is not None
        and output_path.stat().st_mtime_ns
        == previous_timestamp
    ):

        raise RuntimeError(
            f"Stage output was not refreshed: {output_file}"
        )

    load_json(output_path)

    elapsed = round(
        time.perf_counter() - started_at,
        4,
    )

    print(f"STAGE COMPLETED: {name}")
    print(f"Time: {elapsed}s")

    return {
        "stage": name,
        "module": module,
        "status": "success",
        "processing_time_seconds": elapsed,
        "output": output_file,
    }


def page_key(record):

    return (
        record["source"],
        record["pdf_page"],
    )


def build_unified_dataset():

    pages = load_json(
        PROCESSED_DIR / "optimized_pages.json"
    )

    symbol_pages = load_json(
        PROCESSED_DIR / "math_symbol_recovery.json"
    )

    equation_pages = load_json(
        PROCESSED_DIR / "reconstructed_equations.json"
    )

    reviews = load_json(REVIEWED_PATH)

    verified_reviews = {
        page_key(record): record
        for record in reviews
        if record.get("verified") is True
    }

    symbol_lookup = {
        page_key(record): record
        for record in symbol_pages
    }

    equation_lookup = {
        page_key(record): record
        for record in equation_pages
    }

    unified_pages = []

    for page in pages:

        record = dict(page)

        key = page_key(record)

        verified = (
            record.get("accuracy_verified") is True
            and record.get("ready_for_indexing") is True
            and key in verified_reviews
        )

        record["accuracy_verified"] = verified

        record["ready_for_indexing"] = verified

        record["development_index_allowed"] = (
            bool(record.get("text", "").strip())
            and not record.get(
                "validation", {}
            ).get("errors")
        )

        if verified:

            reviewed_text = verified_reviews[key]["text"]

            if record["text"] != reviewed_text:

                raise RuntimeError(
                    f"Reviewed text changed: {key}"
                )

            record["quality_tier"] = (
                "source_reviewed"
            )

        elif record["development_index_allowed"]:

            record["quality_tier"] = (
                "automatic_candidate"
            )

        else:

            record["quality_tier"] = (
                "quarantined"
            )

        if record["subject"] == "mathematics":

            symbols = symbol_lookup.get(key, {})

            equations = equation_lookup.get(key, {})

            record["mathematical_recovery"] = {
                "symbol_recovery_count": symbols.get(
                    "replacement_count", 0
                ),

                "unresolved_symbol_count": symbols.get(
                    "unresolved_symbol_count", 0
                ),

                "recovered_native_candidate": symbols.get(
                    "recovered_text", ""
                ),

                "equation_candidate_count": equations.get(
                    "equation_candidate_count", 0
                ),

                "equation_candidates": [
                    {
                        "expression": equation["expression"],
                        "latex_candidate": equation[
                            "latex_candidate"
                        ],
                        "bbox": equation["bbox"],
                        "flags": equation["flags"],
                        "source_verified": False,
                    }
                    for equation in equations.get(
                        "equations", []
                    )
                ],

                "automatically_applied": False,

                "source_verified": False,
            }

        unified_pages.append(record)

    keys = [
        page_key(record)
        for record in unified_pages
    ]

    if len(keys) != len(set(keys)):

        raise RuntimeError(
            "Duplicate page records detected"
        )

    preserved_reviews = {
        page_key(record)
        for record in unified_pages
        if record["accuracy_verified"]
    }

    if preserved_reviews != set(verified_reviews):

        raise RuntimeError(
            "One or more reviewed pages were not preserved"
        )

    return unified_pages


def main():

    started_at = time.perf_counter()

    print("=" * 75)
    print("UNIFIED AUTOMATED INGESTION PIPELINE")
    print("=" * 75)

    reviews = load_json(REVIEWED_PATH)

    verified_count = sum(
        record.get("verified") is True
        for record in reviews
    )

    print("Existing reviewed pages:", verified_count)

    review_snapshot = REVIEWED_PATH.read_bytes()

    stage_reports = []

    for name, module, output_file in STAGES:

        report = run_stage(
            name,
            module,
            output_file,
        )

        stage_reports.append(report)

    pages = build_unified_dataset()

    if REVIEWED_PATH.read_bytes() != review_snapshot:

        raise RuntimeError(
            "Original review file was modified"
        )

    subject_summary = {}

    for subject in (
        "english",
        "tamil",
        "mathematics",
    ):

        records = [
            page for page in pages
            if page["subject"] == subject
        ]

        subject_summary[subject] = {
            "total_pages": len(records),

            "source_reviewed": sum(
                page["accuracy_verified"]
                for page in records
            ),

            "development_index_allowed": sum(
                page["development_index_allowed"]
                for page in records
            ),

            "quality_tiers": dict(
                Counter(
                    page["quality_tier"]
                    for page in records
                )
            ),
        }

    report = {
        "status": "success",

        "total_pages": len(pages),

        "source_reviewed_pages": sum(
            page["accuracy_verified"]
            for page in pages
        ),

        "automatic_candidate_pages": sum(
            page["quality_tier"] == "automatic_candidate"
            for page in pages
        ),

        "quarantined_pages": sum(
            page["quality_tier"] == "quarantined"
            for page in pages
        ),

        "development_index_allowed": sum(
            page["development_index_allowed"]
            for page in pages
        ),

        "verified_index_allowed": sum(
            page["ready_for_indexing"]
            for page in pages
        ),

        "symbol_recovery_candidates": sum(
            page.get(
                "mathematical_recovery", {}
            ).get("symbol_recovery_count", 0)
            for page in pages
        ),

        "equation_candidates": sum(
            page.get(
                "mathematical_recovery", {}
            ).get("equation_candidate_count", 0)
            for page in pages
        ),

        "original_reviews_preserved": True,

        "subjects": subject_summary,

        "stages": stage_reports,

        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    save_json(OUTPUT_PATH, pages)

    save_json(REPORT_PATH, report)

    print("\n" + "=" * 75)
    print("UNIFIED PIPELINE SUMMARY")
    print("=" * 75)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nUnified dataset:", OUTPUT_PATH)

    print("Pipeline report:", REPORT_PATH)


if __name__ == "__main__":
    main()
