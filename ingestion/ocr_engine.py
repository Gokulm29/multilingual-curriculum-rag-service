
import logging
import time
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image


logger = logging.getLogger(__name__)


LANGUAGE_MAP = {
    "english": "eng",
    "tamil": "tam+eng",
    "mathematics": "tam+eng",
}

DEFAULT_DPI = 300
OCR_TIMEOUT = 120


def verify_ocr() -> dict:
    """Verify Tesseract and required language availability."""

    try:
        version = str(
            pytesseract.get_tesseract_version()
        )

        languages = pytesseract.get_languages(
            config=""
        )

        required_languages = {"eng", "tam"}

        missing_languages = sorted(
            required_languages - set(languages)
        )

        return {
            "status": (
                "ready"
                if not missing_languages
                else "not_ready"
            ),
            "version": version,
            "available_languages": languages,
            "missing_languages": missing_languages,
        }

    except Exception as error:
        logger.exception("OCR verification failed")

        return {
            "status": "failed",
            "error": str(error),
        }


def render_pdf_page(
    pdf_path: str | Path,
    page_number: int,
    dpi: int = DEFAULT_DPI,
) -> Image.Image:
    """Render a one-based PDF page as an RGB image."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not 72 <= dpi <= 600:
        raise ValueError(
            "DPI must be between 72 and 600."
        )

    with pymupdf.open(pdf_path) as document:

        if not 1 <= page_number <= len(document):
            raise ValueError(
                f"Invalid PDF page: {page_number}"
            )

        page = document[page_number - 1]

        pixmap = page.get_pixmap(
            dpi=dpi,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )

        image = Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples,
        )

    return image


def extract_page_ocr(
    pdf_path: str | Path,
    page_number: int,
    subject: str,
    dpi: int = DEFAULT_DPI,
) -> dict:
    """Extract page text using subject-aware OCR."""

    subject = subject.strip().lower()

    if subject not in LANGUAGE_MAP:
        raise ValueError(
            f"Unsupported subject: {subject}"
        )

    started_at = time.perf_counter()

    language = LANGUAGE_MAP[subject]

    image = render_pdf_page(
        pdf_path=pdf_path,
        page_number=page_number,
        dpi=dpi,
    )

    try:
        text = pytesseract.image_to_string(
            image,
            lang=language,
            config="--oem 1 --psm 3",
            timeout=OCR_TIMEOUT,
        ).strip()

    finally:
        image.close()

    elapsed = round(
        time.perf_counter() - started_at,
        3,
    )

    result = {
        "source": Path(pdf_path).name,
        "subject": subject,
        "pdf_page": page_number,
        "extraction_method": "tesseract_ocr",
        "ocr_language": language,
        "dpi": dpi,
        "text": text,
        "character_count": len(text),
        "processing_time_seconds": elapsed,
        "status": "success" if text else "empty",
        "accuracy_verified": False,
    }

    logger.info(
        "OCR completed: subject=%s page=%s "
        "characters=%s latency=%s",
        subject,
        page_number,
        len(text),
        elapsed,
    )

    return result


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            verify_ocr(),
            ensure_ascii=False,
            indent=4,
        )
    )
