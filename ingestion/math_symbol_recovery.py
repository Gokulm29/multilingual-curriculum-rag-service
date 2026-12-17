
import json
import time
import unicodedata

from pathlib import Path
from collections import Counter

import pymupdf


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_PATH = (
    PROCESSED_DIR / "math_symbol_recovery.json"
)

REPORT_PATH = (
    PROCESSED_DIR / "math_symbol_recovery_report.json"
)


# Proposed font-specific mappings.
# These require original glyph verification.
FONT_SYMBOL_MAP = {

    "EuclidSymbol": {
        "\u00b4": "\u00d7",
        "\u00b9": "\u2260",
        "\u00c7": "\u2229",
        "\u00c8": "\u222a",
        "\u00cd": "\u2286",
        "\u00ce": "\u2208",
    },

    "EuclidSymbol-Italic": {
        "f": "\u2205",
        "\u00ce": "\u2208",
    },

    "SymbolMT": {
        "\u00ce": "\u2208",
    },
}


AMBIGUOUS_SYMBOLS = {
    "EuclidSymbol": {
        "D",
        "\\",
        "\u00a2",
        "\u00ae",
    }
}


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
            indent=4,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def recover_character(character, font):

    mapping = FONT_SYMBOL_MAP.get(
        font,
        {},
    )

    return mapping.get(
        character,
        character,
    )


def is_unresolved_symbol(character, font):

    if unicodedata.category(character) == "Co":
        return True

    if character == "\ufffd":
        return True

    if character in AMBIGUOUS_SYMBOLS.get(
        font,
        set(),
    ):
        return True

    return False


def recover_page(page, page_number):

    raw = page.get_text("rawdict")

    recovered_blocks = []

    replacements = []

    unresolved_symbols = []

    original_lines = []

    recovered_lines = []

    for block in raw["blocks"]:

        block_lines = []

        for line in block.get("lines", []):

            original_line = []

            recovered_line = []

            recovered_spans = []

            for span in line["spans"]:

                font = span["font"]

                original_chars = []

                recovered_chars = []

                for char in span["chars"]:

                    original = char["c"]

                    recovered = recover_character(
                        original,
                        font,
                    )

                    original_chars.append(
                        original
                    )

                    recovered_chars.append(
                        recovered
                    )

                    if original != recovered:

                        replacements.append({
                            "pdf_page": page_number,
                            "font": font,
                            "original": original,
                            "recovered": recovered,
                            "original_unicode": (
                                f"U+{ord(original):04X}"
                            ),
                            "recovered_unicode": (
                                f"U+{ord(recovered):04X}"
                            ),
                            "bbox": list(
                                char["bbox"]
                            ),
                            "source_verified": False,
                        })

                    if is_unresolved_symbol(
                        recovered,
                        font,
                    ):

                        unresolved_symbols.append({
                            "pdf_page": page_number,
                            "font": font,
                            "character": recovered,
                            "unicode": (
                                f"U+{ord(recovered):04X}"
                            ),
                            "bbox": list(
                                char["bbox"]
                            ),
                        })

                original_text = "".join(
                    original_chars
                )

                recovered_text = "".join(
                    recovered_chars
                )

                original_line.append(
                    original_text
                )

                recovered_line.append(
                    recovered_text
                )

                recovered_spans.append({
                    "font": font,
                    "original_text": original_text,
                    "recovered_text": recovered_text,
                    "bbox": list(span["bbox"]),
                })

            original_text = "".join(
                original_line
            )

            recovered_text = "".join(
                recovered_line
            )

            original_lines.append(
                original_text
            )

            recovered_lines.append(
                recovered_text
            )

            block_lines.append({
                "original_text": original_text,
                "recovered_text": recovered_text,
                "bbox": list(line["bbox"]),
                "spans": recovered_spans,
            })

        if block_lines:

            recovered_blocks.append({
                "bbox": list(block["bbox"]),
                "lines": block_lines,
            })

    original_text = "\n".join(
        original_lines
    )

    recovered_text = "\n".join(
        recovered_lines
    )

    return {
        "subject": "mathematics",
        "medium": "tamil",
        "pdf_page": page_number,
        "original_text": original_text,
        "recovered_text": recovered_text,
        "replacement_count": len(replacements),
        "unresolved_symbol_count": len(
            unresolved_symbols
        ),
        "replacements": replacements,
        "unresolved_symbols": unresolved_symbols,
        "blocks": recovered_blocks,
        "verification_status": (
            "symbol_recovery_candidate"
        ),
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }


def test_symbol_mapping():

    assert recover_character(
        "f",
        "Euclid-Italic",
    ) == "f"

    assert recover_character(
        "f",
        "EuclidSymbol-Italic",
    ) == "\u2205"

    assert recover_character(
        "\u00b4",
        "EuclidSymbol",
    ) == "\u00d7"

    assert recover_character(
        "\u00ce",
        "EuclidSymbol",
    ) == "\u2208"

    assert recover_character(
        "\u00b9",
        "EuclidSymbol",
    ) == "\u2260"

    assert recover_character(
        "x",
        "Euclid-Italic",
    ) == "x"

    assert recover_character(
        "\u00ae",
        "EuclidSymbol",
    ) == "\u00ae"

    print("Symbol mapping unit checks: PASSED")


def main():

    started_at = time.perf_counter()

    test_symbol_mapping()

    pdf_files = list(
        RAW_DIR.glob("*Mathematics*.pdf")
    )

    if len(pdf_files) != 1:

        raise RuntimeError(
            "Expected exactly one mathematics PDF"
        )

    pdf_path = pdf_files[0]

    results = []

    print("\n" + "=" * 75)
    print("FONT-AWARE MATHEMATICAL SYMBOL RECOVERY")
    print("=" * 75)

    print("Source:", pdf_path.name)

    with pymupdf.open(pdf_path) as document:

        for index, page in enumerate(document):

            result = recover_page(
                page,
                index + 1,
            )

            result["source"] = pdf_path.name

            results.append(result)

            print(
                f"PDF page {index + 1:2} | "
                f"Recovery candidates: "
                f"{result['replacement_count']:3} | "
                f"Unresolved: "
                f"{result['unresolved_symbol_count']:3}"
            )

    replacement_summary = Counter()

    unresolved_summary = Counter()

    for page in results:

        for item in page["replacements"]:

            key = (
                f"{item['font']} | "
                f"{item['original']} -> "
                f"{item['recovered']}"
            )

            replacement_summary[key] += 1

        for item in page["unresolved_symbols"]:

            key = (
                f"{item['font']} | "
                f"{item['unicode']}"
            )

            unresolved_summary[key] += 1

    normal_f_before = 0

    normal_f_after = 0

    for page in results:

        for block in page["blocks"]:

            for line in block["lines"]:

                for span in line["spans"]:

                    if span["font"] == "Euclid-Italic":

                        normal_f_before += (
                            span["original_text"].count("f")
                        )

                        normal_f_after += (
                            span["recovered_text"].count("f")
                        )

    if normal_f_before != normal_f_after:

        raise RuntimeError(
            "Normal function variables were modified"
        )

    report = {
        "source": pdf_path.name,

        "total_pages": len(results),

        "pages_with_recovery_candidates": sum(
            page["replacement_count"] > 0
            for page in results
        ),

        "total_recovery_candidates": sum(
            page["replacement_count"]
            for page in results
        ),

        "total_unresolved_symbols": sum(
            page["unresolved_symbol_count"]
            for page in results
        ),

        "normal_f_before": normal_f_before,

        "normal_f_after": normal_f_after,

        "normal_variables_preserved": (
            normal_f_before == normal_f_after
        ),

        "replacement_summary": dict(
            replacement_summary
        ),

        "unresolved_summary": dict(
            unresolved_summary
        ),

        "source_verified_replacements": 0,

        "ready_for_verified_indexing": 0,

        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    save_json(OUTPUT_PATH, results)

    save_json(REPORT_PATH, report)

    print("\n" + "=" * 75)
    print("SYMBOL RECOVERY SUMMARY")
    print("=" * 75)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nRecovered pages:", OUTPUT_PATH)

    print("Recovery report:", REPORT_PATH)


if __name__ == "__main__":
    main()
