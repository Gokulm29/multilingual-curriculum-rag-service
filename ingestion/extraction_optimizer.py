
import json
import re
import time
import unicodedata

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

from ingestion.text_cleaner import clean_text
from ingestion.quality_validator import validate_extraction


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "batch_validated_pages.json"

OUTPUT_PATH = PROCESSED_DIR / "optimized_pages.json"

REPORT_PATH = PROCESSED_DIR / "optimization_report.json"

SIMILARITY_THRESHOLD = 0.90

MATH_SYMBOLS = set(
    "×÷±∈∉∪∩⊆⊂⊇∅≠≤≥∞=+-*/^"
)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def remove_printing_noise(text):

    removed_lines = []
    retained_lines = []

    for line in text.splitlines():

        stripped = line.strip()

        # Remove standalone publishing filenames.
        if re.fullmatch(
            r".*\.indd(?:\s+\d+)?",
            stripped,
            flags=re.IGNORECASE,
        ):
            removed_lines.append(line)
            continue

        # Remove standalone publishing timestamps.
        if re.fullmatch(
            r"\d{1,2}/\d{1,2}/\d{2,4}"
            r"\s+\d{1,2}:\d{2}"
            r"(?::\d{2})?"
            r"(?:\s*[AP]M)?",
            stripped,
            flags=re.IGNORECASE,
        ):
            removed_lines.append(line)
            continue

        retained_lines.append(line)

    return {
        "text": "\n".join(retained_lines),
        "removed_lines": removed_lines,
    }


def normalize_unicode(text):

    return unicodedata.normalize(
        "NFC",
        text,
    )


def count_math_symbols(text):

    return sum(
        character in MATH_SYMBOLS
        for character in text
    )


def calculate_similarity(first, second):

    if not first or not second:
        return None

    first = re.sub(
        r"\s+",
        " ",
        normalize_unicode(first),
    ).strip().casefold()

    second = re.sub(
        r"\s+",
        " ",
        normalize_unicode(second),
    ).strip().casefold()

    if not first or not second:
        return None

    return round(
        SequenceMatcher(
            None,
            first,
            second,
            autojunk=False,
        ).ratio(),
        4,
    )


def evaluate_candidate(record, text, method):

    cleaned = clean_text(text)

    normalized = normalize_unicode(
        cleaned[0]
    )

    noise_result = remove_printing_noise(
        normalized
    )

    optimized_text = noise_result["text"].strip()

    candidate_record = {
        **record,
        "text": optimized_text,
        "extraction_method": method,
    }

    validation = validate_extraction(
        candidate_record
    )

    replacement_count = optimized_text.count(
        "\ufffd"
    )

    private_use_count = sum(
        unicodedata.category(character) == "Co"
        for character in optimized_text
    )

    control_count = sum(
        unicodedata.category(character) == "Cc"
        and character not in "\n\r\t"
        for character in optimized_text
    )

    score = 100

    score -= len(validation["errors"]) * 25

    score -= min(
        replacement_count * 3,
        40,
    )

    score -= min(
        private_use_count * 3,
        40,
    )

    score -= min(
        control_count * 2,
        20,
    )

    if len(optimized_text) < 50:
        score -= 30

    if record["subject"] in {
        "tamil",
        "mathematics",
    }:

        tamil_ratio = validation.get(
            "tamil_ratio",
            0,
        )

        if tamil_ratio < 0.30:
            score -= 20

    score = max(0, min(100, score))

    return {
        "method": method,
        "text": optimized_text,
        "quality_score": score,
        "character_count": len(optimized_text),
        "replacement_characters": replacement_count,
        "private_use_characters": private_use_count,
        "control_characters": control_count,
        "math_symbol_count": count_math_symbols(
            optimized_text
        ),
        "removed_noise_lines": noise_result[
            "removed_lines"
        ],
        "validation": validation,
    }


def optimize_page(record):

    # Never modify existing manually reviewed text.
    if record.get("accuracy_verified") is True:

        return {
            **record,
            "optimization_status": "manual_review_preserved",
            "optimization_applied": False,
            "optimization_flags": [],
        }

    subject = record["subject"]

    candidates = []

    candidate_sources = [
        (
            "current_selection",
            record.get("text") or "",
        ),
        (
            "native",
            record.get("native_text") or "",
        ),
        (
            "ocr",
            record.get("ocr_text") or "",
        ),
    ]

    for method, text in candidate_sources:

        if not text.strip():
            continue

        candidates.append(
            evaluate_candidate(
                record,
                text,
                method,
            )
        )

    if not candidates:

        return {
            **record,
            "optimization_status": "no_candidate",
            "optimization_applied": False,
            "optimization_flags": [
                "no_extracted_text"
            ],
            "accuracy_verified": False,
            "ready_for_indexing": False,
        }

    # Prefer the current selection when quality
    # scores are equal to avoid unnecessary changes.
    preference = {
        "current_selection": 0,
        "native": 1,
        "ocr": 2,
    }

    candidates.sort(
        key=lambda item: (
            bool(item["validation"]["errors"]),
            -item["quality_score"],
            preference[item["method"]],
        )
    )

    best = candidates[0]

    native = next(
        (
            item for item in candidates
            if item["method"] == "native"
        ),
        None,
    )

    ocr = next(
        (
            item for item in candidates
            if item["method"] == "ocr"
        ),
        None,
    )

    similarity = None

    if native and ocr:

        similarity = calculate_similarity(
            native["text"],
            ocr["text"],
        )

    flags = []

    if best["validation"]["errors"]:
        flags.append("structural_quality_errors")

    if similarity is None:

        flags.append(
            "independent_comparison_unavailable"
        )

    elif similarity < SIMILARITY_THRESHOLD:

        flags.append(
            "native_ocr_disagreement"
        )

    if record.get("printed_page") is None:

        flags.append(
            "printed_page_missing"
        )

    if record.get("content_type") == "unknown":

        flags.append(
            "content_type_uncertain"
        )

    if subject == "tamil":

        flags.append(
            "tamil_semantic_accuracy_unconfirmed"
        )

    if subject == "mathematics":

        flags.append(
            "formula_accuracy_unconfirmed"
        )

        if native and ocr:

            if (
                native["math_symbol_count"]
                != ocr["math_symbol_count"]
            ):

                flags.append(
                    "math_symbol_count_disagreement"
                )

    original_text = record.get("text") or ""

    text_changed = (
        best["text"] != original_text
    )

    if best["validation"]["errors"]:

        status = "failed_quality_checks"

    elif flags:

        status = "optimized_requires_review"

    else:

        status = "automatic_checks_passed"

    selected_method = best["method"]

    if selected_method == "current_selection":

        selected_method = record.get(
            "extraction_method",
            "unknown",
        )

    return {
        **record,
        "original_selected_text": original_text,
        "text": best["text"],
        "extraction_method": selected_method,
        "optimization_status": status,
        "optimization_applied": text_changed,
        "optimization_quality_score": best[
            "quality_score"
        ],
        "optimization_flags": flags,
        "native_ocr_similarity": similarity,
        "removed_noise_lines": best[
            "removed_noise_lines"
        ],
        "candidate_quality": [
            {
                key: value
                for key, value in candidate.items()
                if key != "text"
            }
            for candidate in candidates
        ],
        "validation": best["validation"],
        "verification_status": (
            "automatic_checks_only"
        ),
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }


def main():

    started_at = time.perf_counter()

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Missing input: {INPUT_PATH}"
        )

    pages = load_json(INPUT_PATH)

    results = []

    print("=" * 75)
    print("AUTOMATED EXTRACTION QUALITY OPTIMIZER")
    print("=" * 75)

    print("Total input pages:", len(pages))

    for record in pages:

        optimized = optimize_page(record)

        results.append(optimized)

        score = optimized.get(
            "optimization_quality_score",
            "N/A",
        )

        print(
            f"{optimized['subject']:12} | "
            f"PDF page {optimized['pdf_page']:2} | "
            f"Score: {str(score):3} | "
            f"{optimized['optimization_status']}"
        )

    # Ensure manual review content was not changed.
    for original, optimized in zip(
        pages,
        results,
    ):

        if original.get("accuracy_verified") is True:

            if original["text"] != optimized["text"]:

                raise RuntimeError(
                    "Manual review text was modified"
                )

    subject_summary = {}

    for subject in (
        "english",
        "tamil",
        "mathematics",
    ):

        records = [
            item
            for item in results
            if item["subject"] == subject
        ]

        subject_summary[subject] = {
            "total_pages": len(records),
            "status": dict(
                Counter(
                    item["optimization_status"]
                    for item in records
                )
            ),
            "text_modified": sum(
                item["optimization_applied"]
                for item in records
            ),
            "selected_methods": dict(
                Counter(
                    item.get(
                        "extraction_method",
                        "unknown",
                    )
                    for item in records
                )
            ),
        }

    summary = {
        "total_pages": len(results),

        "manual_reviews_preserved": sum(
            item["optimization_status"]
            == "manual_review_preserved"
            for item in results
        ),

        "automatically_assessed_pages": sum(
            item["optimization_status"]
            != "manual_review_preserved"
            for item in results
        ),

        "text_modified_pages": sum(
            item["optimization_applied"]
            for item in results
        ),

        "automatic_checks_passed": sum(
            item["optimization_status"]
            == "automatic_checks_passed"
            for item in results
        ),

        "requires_review": sum(
            item["optimization_status"]
            == "optimized_requires_review"
            for item in results
        ),

        "failed_quality_checks": sum(
            item["optimization_status"] in {
                "failed_quality_checks",
                "no_candidate",
            }
            for item in results
        ),

        "printed_pages_available": sum(
            item.get("printed_page") is not None
            for item in results
        ),

        "ready_for_verified_indexing": sum(
            item.get("ready_for_indexing", False)
            for item in results
        ),

        "removed_noise_lines": sum(
            len(
                item.get(
                    "removed_noise_lines",
                    [],
                )
            )
            for item in results
        ),

        "optimization_flags": dict(
            Counter(
                flag
                for item in results
                for flag in item.get(
                    "optimization_flags",
                    [],
                )
            )
        ),

        "subjects": subject_summary,

        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    save_json(OUTPUT_PATH, results)

    save_json(REPORT_PATH, summary)

    print("\n" + "=" * 75)

    print("OPTIMIZATION SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nOptimized pages:", OUTPUT_PATH)

    print("Optimization report:", REPORT_PATH)


if __name__ == "__main__":
    main()
