
import unicodedata

from ingestion.math_processor import process_math_text


MIN_TEXT_LENGTH = 50

TAMIL_SUBJECTS = {
    "tamil",
    "mathematics",
}


def calculate_tamil_ratio(text: str) -> float:
    """Calculate Tamil character ratio among letters."""

    letters = [
        char for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0.0

    tamil_letters = sum(
        "\u0B80" <= char <= "\u0BFF"
        for char in letters
    )

    return round(
        tamil_letters / len(letters),
        4,
    )


def validate_extraction(record: dict) -> dict:
    """Validate extracted page text."""

    text = record.get("text") or ""
    subject = record.get("subject", "").lower()

    errors = []
    warnings = []

    character_count = len(text.strip())

    replacement_count = text.count("\uFFFD")

    private_use_count = sum(
        unicodedata.category(char) == "Co"
        for char in text
    )

    control_count = sum(
        unicodedata.category(char) == "Cc"
        and char not in "\n\r\t"
        for char in text
    )

    tamil_ratio = calculate_tamil_ratio(text)

    if character_count < MIN_TEXT_LENGTH:
        errors.append(
            "Insufficient extracted text"
        )

    if replacement_count:
        errors.append(
            f"{replacement_count} replacement characters"
        )

    if private_use_count:
        errors.append(
            f"{private_use_count} private-use characters"
        )

    if control_count:
        errors.append(
            f"{control_count} unexpected control characters"
        )

    if subject in TAMIL_SUBJECTS:

        if tamil_ratio == 0:
            errors.append(
                "Tamil text not detected"
            )

        elif tamil_ratio < 0.30:
            warnings.append(
                "Low Tamil character ratio"
            )

    math_analysis = None

    if subject == "mathematics":

        math_analysis = process_math_text(text)

        if math_analysis["legacy_symbol_count"] > 0:
            warnings.append(
                "Potential legacy mathematical symbols"
            )

        if math_analysis["math_line_count"] > 0:
            warnings.append(
                "Mathematical expressions require source verification"
            )

    if record.get("ocr_error"):
        warnings.append(
            "OCR fallback encountered an error"
        )

    if record.get("printed_page") is None:
        warnings.append(
            "Printed textbook page number not verified"
        )

    if subject in TAMIL_SUBJECTS:
        warnings.append(
            "Tamil spelling requires source verification"
        )

    if errors:
        status = "failed_basic_checks"

    elif warnings:
        status = "passed_with_warnings"

    else:
        status = "passed_basic_checks"

    return {
        "subject": subject,
        "pdf_page": record.get("pdf_page"),
        "status": status,
        "character_count": character_count,
        "tamil_ratio": tamil_ratio,
        "replacement_characters": replacement_count,
        "private_use_characters": private_use_count,
        "control_characters": control_count,
        "errors": errors,
        "warnings": warnings,
        "math_analysis": math_analysis,
        "requires_manual_review": True,
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }
