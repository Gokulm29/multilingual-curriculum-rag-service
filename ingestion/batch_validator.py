
import json
import re
import time
import unicodedata

from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher

import pymupdf

from ingestion.quality_validator import validate_extraction
from ingestion.text_cleaner import clean_text


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CLEANED_PATH = PROCESSED_DIR / "all_cleaned_pages.json"
REVIEWED_PATH = PROCESSED_DIR / "reviewed_pages.json"

OUTPUT_PATH = PROCESSED_DIR / "batch_validated_pages.json"
REPORT_PATH = PROCESSED_DIR / "batch_validation_report.json"

SIMILARITY_THRESHOLD = 0.90

CHAPTERS = {
    "english": "Unit 1",
    "tamil": "இயல் 1",
    "mathematics": "உறவுகளும் சார்புகளும்",
}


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


def page_key(record):
    return (
        record["source"],
        record["pdf_page"],
    )


def normalize_for_comparison(text):
    text = unicodedata.normalize("NFC", text)

    text = text.casefold()

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def compare_candidates(native_text, ocr_text):

    if not native_text or not ocr_text:
        return None

    native = normalize_for_comparison(native_text)
    ocr = normalize_for_comparison(ocr_text)

    if not native or not ocr:
        return None

    return round(
        SequenceMatcher(
            None,
            native,
            ocr,
            autojunk=False,
        ).ratio(),
        4,
    )


def detect_printed_page(page, subject=None):

    height = page.rect.height
    width = page.rect.width

    candidates = set()

    for word in page.get_text("words"):

        x0, y0, x1, y1, text = word[:5]
        text = text.strip()

        if not re.fullmatch(r"[0-9]{1,3}", text):
            continue

        number = int(text)

        if not 1 <= number <= 999:
            continue

        center_x = ((x0 + x1) / 2) / width
        position_y = y0 / height

        if subject == "mathematics":

            if not 0.89 <= position_y <= 0.93:
                continue

            left_footer = 0.12 <= center_x <= 0.17
            right_footer = 0.82 <= center_x <= 0.88

            if not (left_footer or right_footer):
                continue

        else:

            if not 0.82 <= position_y <= 0.97:
                continue

            if y1 / height > 0.97:
                continue

            if not 0.35 <= center_x <= 0.65:
                continue

        candidates.add(number)

    if len(candidates) == 1:
        return next(iter(candidates))

    return None


def detect_content_type(subject, text):

    lower = text.casefold()

    if subject == "mathematics":

        if re.search(
            r"பயிற்சி\s*\d|exercise\s*\d",
            lower,
        ):
            return "exercise", "Exercise"

        if re.search(
            r"எடுத்துக்காட்டு|example\s*\d",
            lower,
        ):
            return "worked_example", "Worked examples"

        return "theory", "Mathematics theory"

    if subject == "tamil":

        if re.search(
            r"செய்யுள்|கவிதை|பாடல்",
            text,
        ):
            return "mixed", "Poetry candidate"

        if "உரைநடை" in text:
            return "prose", "உரைநடை"

        return "unknown", None

    sections = []

    patterns = {
        "Grammar": r"\bgrammar\b|\bmodals\b",
        "Vocabulary": r"\bvocabulary\b|\bglossary\b",
        "Writing": r"\bwriting\b|\badvertisement\b",
        "Reading": r"\breading\b|\bbungee.jumping\b",
        "Speaking": r"\bspeaking\b",
        "Listening": r"\blistening\b",
        "Comprehension": r"\bquestions\b",
        "Poetry": r"\bpoem\b|\bpoetry\b",
    }

    for section, pattern in patterns.items():

        if re.search(pattern, lower):
            sections.append(section)

    if len(sections) > 1:
        return "mixed", ", ".join(sections)

    if sections == ["Grammar"]:
        return "grammar", "Grammar"

    if sections == ["Poetry"]:
        return "mixed", "Poetry candidate"

    if sections:
        return "mixed", sections[0]

    return "unknown", None


def validate_candidate(record, text, method):

    cleaned = clean_text(text)

    cleaned_text = cleaned["text"]

    candidate = {
        **record,
        "text": cleaned_text,
        "extraction_method": method,
    }

    validation = validate_extraction(candidate)

    return {
        "text": cleaned_text,
        "method": method,
        "validation": validation,
    }


def assess_page(record, review, pdf_page):

    subject = record["subject"]

    native_text = record.get("native_text") or ""
    ocr_text = record.get("ocr_text") or ""

    similarity = compare_candidates(
        native_text,
        ocr_text,
    )

    detected_page = detect_printed_page(pdf_page, subject=subject)

    content_type, section = detect_content_type(
        subject,
        record.get("text", ""),
    )

    flags = []

    result = {
        **record,
        "chapter": CHAPTERS.get(subject),
        "section": section,
        "content_type": content_type,
        "printed_page": detected_page,
        "page_number": detected_page,
        "native_ocr_similarity": similarity,
        "metadata_verified": False,
        "accuracy_verified": False,
        "ready_for_indexing": False,
        "verification_status": "automatic_review_pending",
    }

    if review and review.get("verified") is True:

        result.update({
            "text": review["text"],
            "chapter": review.get("chapter"),
            "section": review.get("section"),
            "content_type": review.get("content_type"),
            "printed_page": review.get("printed_page"),
            "page_number": review.get("printed_page"),
        })

        validation = validate_extraction(result)

        printed_page = result.get("printed_page")

        valid_metadata = (
            isinstance(printed_page, int)
            and not isinstance(printed_page, bool)
            and printed_page > 0
            and bool(result.get("chapter"))
            and review.get("subject") == subject
            and result.get("content_type") in {
                "prose", "poem", "theory",
                "worked_example", "exercise",
                "grammar", "mixed", "other",
            }
        )

        if not validation["errors"] and valid_metadata:

            result.update({
                "verification_status": "manually_verified",
                "metadata_verified": True,
                "accuracy_verified": True,
                "ready_for_indexing": True,
                "quality_status": "manual_review_preserved",
                "validation": validation,
                "review_flags": [],
            })

            return result

        flags.append("manual_review_requires_recheck")

        result.update({
            "quality_status": "manual_review_failed_checks",
            "validation": validation,
            "review_flags": flags,
        })

        return result

    validation = validate_extraction(result)

    if validation["errors"]:
        flags.append("basic_quality_errors")

    if detected_page is None:
        flags.append("printed_page_not_detected")

    if content_type == "unknown":
        flags.append("content_type_uncertain")

    if similarity is None:
        flags.append("independent_comparison_unavailable")

    elif similarity < SIMILARITY_THRESHOLD:
        flags.append("native_ocr_disagreement")

    if subject == "tamil":
        flags.append("tamil_spelling_review_required")

    if subject == "mathematics":
        flags.append("mathematical_accuracy_review_required")

    if flags:
        quality_status = "requires_review"
    else:
        quality_status = "automatic_checks_passed"

    result.update({
        "quality_status": quality_status,
        "validation": validation,
        "review_flags": flags,
    })

    return result


def main():

    started_at = time.perf_counter()

    pages = load_json(CLEANED_PATH)
    reviews = load_json(REVIEWED_PATH)

    review_map = {
        page_key(review): review
        for review in reviews
    }

    if len(review_map) != len(reviews):
        raise ValueError("Duplicate manual review records")

    results = []

    print("=" * 65)
    print("AUTOMATED BATCH VALIDATION")
    print("=" * 65)

    print("Total pages:", len(pages))
    print("Saved reviews:", len(reviews))

    for record in pages:

        source = record["source"]
        pdf_path = RAW_DIR / Path(source).name

        with pymupdf.open(pdf_path) as document:

            page = document[record["pdf_page"] - 1]

            result = assess_page(
                record,
                review_map.get(page_key(record)),
                page,
            )

        results.append(result)

        print(
            f"{result['subject']:12} | "
            f"PDF page {result['pdf_page']:2} | "
            f"Printed: {str(result['printed_page']):4} | "
            f"{result['quality_status']}"
        )

    subject_summary = {}

    for subject in CHAPTERS:

        subject_pages = [
            item for item in results
            if item["subject"] == subject
        ]

        subject_summary[subject] = {
            "total_pages": len(subject_pages),
            "manually_verified": sum(
                item["accuracy_verified"]
                for item in subject_pages
            ),
            "quality_status": dict(
                Counter(
                    item["quality_status"]
                    for item in subject_pages
                )
            ),
            "printed_pages_detected": sum(
                item["printed_page"] is not None
                for item in subject_pages
            ),
        }

    summary = {
        "total_pages": len(results),
        "manual_reviews_preserved": sum(
            item["quality_status"] == "manual_review_preserved"
            for item in results
        ),
        "automatic_checks_passed": sum(
            item["quality_status"] == "automatic_checks_passed"
            for item in results
        ),
        "requires_review": sum(
            item["quality_status"] in {
                "requires_review",
                "manual_review_failed_checks",
            }
            for item in results
        ),
        "printed_pages_available": sum(
            item["printed_page"] is not None
            for item in results
        ),
        "ready_for_verified_indexing": sum(
            item["ready_for_indexing"]
            for item in results
        ),
        "review_flags": dict(
            Counter(
                flag
                for item in results
                for flag in item["review_flags"]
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

    print("\n" + "=" * 65)
    print("BATCH VALIDATION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nValidated pages:", OUTPUT_PATH)
    print("Validation report:", REPORT_PATH)


if __name__ == "__main__":
    main()
