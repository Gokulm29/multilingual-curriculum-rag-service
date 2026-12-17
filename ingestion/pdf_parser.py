
import logging
import time
import unicodedata
from pathlib import Path

import pymupdf

from ingestion.ocr_engine import extract_page_ocr


logger = logging.getLogger(__name__)

SUPPORTED_SUBJECTS = {
    "english",
    "tamil",
    "mathematics",
}


def get_pdf_info(pdf_path: str | Path) -> dict:
    """Return basic PDF metadata."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    with pymupdf.open(pdf_path) as document:
        return {
            "filename": pdf_path.name,
            "total_pages": len(document),
            "file_size_bytes": pdf_path.stat().st_size,
        }


def analyze_text(text: str) -> dict:
    """Detect basic Unicode extraction problems."""

    return {
        "character_count": len(text),
        "replacement_characters": text.count("\uFFFD"),
        "private_use_characters": sum(
            unicodedata.category(char) == "Co"
            for char in text
        ),
        "tamil_characters": sum(
            "\u0B80" <= char <= "\u0BFF"
            for char in text
        ),
    }


def extract_text_blocks(page) -> list[dict]:
    """Extract text blocks with layout coordinates."""

    blocks = []

    for block in page.get_text("dict")["blocks"]:

        if block.get("type") != 0:
            continue

        lines = []

        for line in block.get("lines", []):

            text = "".join(
                span.get("text", "")
                for span in line.get("spans", [])
            ).strip()

            if text:
                lines.append(text)

        text = "\n".join(lines).strip()

        if not text:
            continue

        x0, y0, x1, y1 = block["bbox"]

        blocks.append({
            "text": text,
            "bbox": [x0, y0, x1, y1],
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
        })

    return blocks


def order_blocks(
    blocks: list[dict],
    page_width: float,
) -> tuple[list[dict], str]:
    """Apply basic column-aware reading order."""

    midpoint = page_width / 2
    tolerance = page_width * 0.025

    left = []
    right = []
    spanning = []

    for block in blocks:

        if block["x1"] <= midpoint + tolerance:
            left.append(block)

        elif block["x0"] >= midpoint - tolerance:
            right.append(block)

        else:
            spanning.append(block)

    def sort_blocks(items):
        return sorted(
            items,
            key=lambda item: (
                item["y0"],
                item["x0"],
            ),
        )

    left_chars = sum(len(b["text"]) for b in left)
    right_chars = sum(len(b["text"]) for b in right)

    if left_chars < 100 or right_chars < 100:
        return sort_blocks(blocks), "single_or_mixed"

    overlap = min(
        max(b["y1"] for b in left),
        max(b["y1"] for b in right),
    ) - max(
        min(b["y0"] for b in left),
        min(b["y0"] for b in right),
    )

    if overlap < 20:
        return sort_blocks(blocks), "single_or_mixed"

    ordered = []

    remaining_left = sort_blocks(left)
    remaining_right = sort_blocks(right)

    for anchor in sort_blocks(spanning):

        before_left = [
            b for b in remaining_left
            if b["y0"] < anchor["y0"]
        ]

        before_right = [
            b for b in remaining_right
            if b["y0"] < anchor["y0"]
        ]

        ordered.extend(before_left)
        ordered.extend(before_right)
        ordered.append(anchor)

        remaining_left = [
            b for b in remaining_left
            if b["y0"] >= anchor["y0"]
        ]

        remaining_right = [
            b for b in remaining_right
            if b["y0"] >= anchor["y0"]
        ]

    ordered.extend(remaining_left)
    ordered.extend(remaining_right)

    return ordered, "two_column"


def extract_native_page(
    pdf_path: str | Path,
    page_number: int,
) -> dict:
    """Extract native text with layout information."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    with pymupdf.open(pdf_path) as document:

        if not 1 <= page_number <= len(document):
            raise ValueError(
                f"Invalid PDF page: {page_number}"
            )

        page = document[page_number - 1]

        blocks = extract_text_blocks(page)

        ordered_blocks, layout = order_blocks(
            blocks,
            page.rect.width,
        )

        text = "\n\n".join(
            block["text"]
            for block in ordered_blocks
        )

        return {
            "source": pdf_path.name,
            "pdf_page": page_number,
            "text": text,
            "layout": layout,
            "block_count": len(blocks),
            "ordered_block_count": len(ordered_blocks),
            "blocks": ordered_blocks,
            "quality": analyze_text(text),
        }


def extract_subject_page(
    pdf_path: str | Path,
    page_number: int,
    subject: str,
) -> dict:
    """Perform subject-aware hybrid extraction."""

    subject = subject.strip().lower()

    if subject not in SUPPORTED_SUBJECTS:
        raise ValueError(
            f"Unsupported subject: {subject}"
        )

    started_at = time.perf_counter()

    native = extract_native_page(
        pdf_path,
        page_number,
    )

    native_quality = native["quality"]

    needs_ocr = (
        subject in {"tamil", "mathematics"}
        or native_quality["character_count"] < 50
        or native_quality["replacement_characters"] > 0
        or native_quality["private_use_characters"] > 0
    )

    ocr = None
    ocr_error = None

    if needs_ocr:
        try:
            ocr = extract_page_ocr(
                pdf_path=pdf_path,
                page_number=page_number,
                subject=subject,
            )

        except Exception as error:
            ocr_error = str(error)
            logger.warning(
                "OCR failed for page %s: %s",
                page_number,
                error,
            )

    selected_text = native["text"]
    method = "pymupdf_layout"

    if ocr and ocr["text"].strip():

        if subject == "tamil":
            selected_text = ocr["text"]
            method = "tesseract_ocr"

        elif len(native["text"].strip()) < 50:
            selected_text = ocr["text"]
            method = "tesseract_ocr"

    if subject == "mathematics" and method != "tesseract_ocr":
        method = "native_with_ocr_reference"

    return {
        "source": Path(pdf_path).name,
        "subject": subject,
        "standard": 10,
        "medium": (
            "english"
            if subject == "english"
            else "tamil"
        ),
        "pdf_page": page_number,
        "printed_page": None,
        "extraction_method": method,
        "layout": native["layout"],
        "text": selected_text,
        "native_text": native["text"],
        "ocr_text": ocr["text"] if ocr else None,
        "native_quality": native_quality,
        "selected_quality": analyze_text(selected_text),
        "ocr_error": ocr_error,
        "block_count": native["block_count"],
        "ordered_block_count": native["ordered_block_count"],
        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            3,
        ),
        "verification_status": "pending",
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }
