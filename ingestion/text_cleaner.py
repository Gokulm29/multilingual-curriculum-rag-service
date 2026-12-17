
import re
import unicodedata

from ingestion.quality_validator import (
    validate_extraction,
)


# Known formatting controls.
# Do not remove unknown corrupted characters.
FORMATTING_CONTROLS = {
    "\x07": "",
    "\x0b": "\n",
    "\x0c": "\n",
}


def clean_text(text: str) -> tuple[str, dict]:
    """Conservative Unicode-aware text cleaning."""

    original = text or ""

    cleaned = unicodedata.normalize(
        "NFC",
        original,
    )

    cleaned = cleaned.replace("\r\n", "\n")
    cleaned = cleaned.replace("\r", "\n")

    changes = []

    for character, replacement in (
        FORMATTING_CONTROLS.items()
    ):

        count = cleaned.count(character)

        if count:

            cleaned = cleaned.replace(
                character,
                replacement,
            )

            changes.append({
                "type": "formatting_control",
                "unicode": f"U+{ord(character):04X}",
                "count": count,
            })

    cleaned = cleaned.replace("\u00A0", " ")

    # Preserve line breaks and indentation.
    cleaned = "\n".join(
        line.rstrip()
        for line in cleaned.split("\n")
    )

    # Preserve paragraph and stanza boundaries.
    cleaned = re.sub(
        r"\n{4,}",
        "\n\n\n",
        cleaned,
    )

    cleaned = cleaned.strip()

    return cleaned, {
        "original_characters": len(original),
        "cleaned_characters": len(cleaned),
        "changes": changes,
        "text_modified": original != cleaned,
    }


def evaluate_candidate(
    record: dict,
    text: str,
    method: str,
) -> dict:
    """Clean and validate an extraction candidate."""

    cleaned, cleaning_report = clean_text(text)

    candidate = {
        **record,
        "text": cleaned,
        "extraction_method": method,
    }

    validation = validate_extraction(candidate)

    return {
        "method": method,
        "text": cleaned,
        "cleaning_report": cleaning_report,
        "validation": validation,
    }


def clean_page(record: dict) -> dict:
    """Compare extraction candidates conservatively."""

    subject = record["subject"]

    candidates = []

    native_text = record.get("native_text") or ""
    ocr_text = record.get("ocr_text") or ""

    if native_text.strip():

        candidates.append(
            evaluate_candidate(
                record,
                native_text,
                "pymupdf_layout",
            )
        )

    if ocr_text.strip():

        candidates.append(
            evaluate_candidate(
                record,
                ocr_text,
                "tesseract_ocr",
            )
        )

    if not candidates:

        candidates.append(
            evaluate_candidate(
                record,
                record.get("text") or "",
                record.get(
                    "extraction_method",
                    "unknown",
                ),
            )
        )

    def candidate_score(candidate):

        quality = candidate["validation"]

        corruption = (
            quality["replacement_characters"]
            + quality["private_use_characters"]
            + quality["control_characters"]
        )

        preferred_method = (
            "tesseract_ocr"
            if subject == "tamil"
            else "pymupdf_layout"
        )

        return (
            len(quality["errors"]),
            corruption,
            candidate["method"] != preferred_method,
        )

    selected = min(
        candidates,
        key=candidate_score,
    )

    return {
        **record,
        "original_selected_text": record.get("text"),
        "text": selected["text"],
        "extraction_method": selected["method"],
        "cleaning_report": selected["cleaning_report"],
        "validation": selected["validation"],
        "cleaned_candidates": candidates,
        "verification_status": "pending",
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }
