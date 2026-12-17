
import json
import time
import re

from pathlib import Path
from collections import Counter

import pymupdf

from ingestion.math_symbol_recovery import recover_character


BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_PATH = PROCESSED_DIR / "reconstructed_equations.json"

REPORT_PATH = PROCESSED_DIR / "equation_reconstruction_report.json"


BASELINE_TOLERANCE = 1.5

MAX_HORIZONTAL_GAP = 12.0

MATH_OPERATORS = set(
    "=×∈∉∪∩≠≤≥⊆⊂+-−<>"
)

LATEX_MAP = {
    "×": r"\times ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "≠": r"\neq ",
    "≤": r"\leq ",
    "≥": r"\geq ",
    "⊆": r"\subseteq ",
    "⊂": r"\subset ",
    "∅": r"\varnothing ",
    "−": "-",
    "{": r"\{",
    "}": r"\}",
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


def extract_math_characters(page):

    characters = []

    for block in page.get_text("rawdict")["blocks"]:

        for line in block.get("lines", []):

            for span in line["spans"]:

                font = span["font"]

                if not (
                    font.startswith("Euclid")
                    or font == "SymbolMT"
                ):
                    continue

                for char in span["chars"]:

                    original = char["c"]

                    if original.isspace():
                        continue

                    x, y = char["origin"]

                    recovered = recover_character(
                        original,
                        font,
                    )

                    characters.append({
                        "original": original,
                        "character": recovered,
                        "font": font,
                        "x": float(x),
                        "y": float(y),
                        "bbox": list(char["bbox"]),
                        "symbol_recovered": (
                            original != recovered
                        ),
                    })

    return characters


def group_by_baseline(characters):

    ordered = sorted(
        characters,
        key=lambda item: (
            item["y"],
            item["x"],
        ),
    )

    groups = []

    for char in ordered:

        if not groups:

            groups.append({
                "baseline": char["y"],
                "characters": [char],
            })

            continue

        current = groups[-1]

        if abs(
            char["y"] - current["baseline"]
        ) <= BASELINE_TOLERANCE:

            current["characters"].append(char)

        else:

            groups.append({
                "baseline": char["y"],
                "characters": [char],
            })

    return groups


def split_horizontal_regions(characters):

    ordered = sorted(
        characters,
        key=lambda item: item["x"],
    )

    if not ordered:
        return []

    regions = [[ordered[0]]]

    previous_right = ordered[0]["bbox"][2]

    for char in ordered[1:]:

        gap = (
            char["bbox"][0]
            - previous_right
        )

        if gap > MAX_HORIZONTAL_GAP:

            regions.append([char])

            previous_right = char["bbox"][2]

        else:

            regions[-1].append(char)

            previous_right = max(
                previous_right,
                char["bbox"][2],
            )

    return regions


def reconstruct_expression(characters):

    ordered = sorted(
        characters,
        key=lambda item: item["x"],
    )

    return "".join(
        item["character"]
        for item in ordered
    )


def is_equation_candidate(text):

    if len(text) < 3:
        return False

    if not any(
        char in MATH_OPERATORS
        for char in text
    ):
        return False

    if not any(
        char.isalnum()
        for char in text
    ):
        return False

    return True


def validate_expression(text):

    flags = []

    brackets = {
        ")": "(",
        "]": "[",
        "}": "{",
    }

    stack = []

    for char in text:

        if char in "([{":

            stack.append(char)

        elif char in brackets:

            if (
                not stack
                or stack[-1] != brackets[char]
            ):

                flags.append(
                    "unbalanced_brackets"
                )

                break

            stack.pop()

    if stack:

        flags.append(
            "unbalanced_brackets"
        )

    if text[-1:] in MATH_OPERATORS:

        flags.append(
            "trailing_operator"
        )

    if text[0] in "=×∈∉∪∩≠≤≥":

        flags.append(
            "leading_operator"
        )

    if "\ufffd" in text:

        flags.append(
            "replacement_character"
        )

    if any(
        0xE000 <= ord(char) <= 0xF8FF
        for char in text
    ):

        flags.append(
            "private_use_character"
        )

    return sorted(set(flags))


def to_latex(text):

    return "".join(
        LATEX_MAP.get(char, char)
        for char in text
    )


def reconstruct_page(page, page_number):

    characters = extract_math_characters(
        page
    )

    baseline_groups = group_by_baseline(
        characters
    )

    equations = []

    for group in baseline_groups:

        regions = split_horizontal_regions(
            group["characters"]
        )

        for region in regions:

            text = reconstruct_expression(
                region
            )

            if not is_equation_candidate(text):
                continue

            flags = validate_expression(
                text
            )

            recovered_symbols = sum(
                item["symbol_recovered"]
                for item in region
            )

            if recovered_symbols:

                flags.append(
                    "unverified_symbol_mapping"
                )

            bbox = [
                min(c["bbox"][0] for c in region),
                min(c["bbox"][1] for c in region),
                max(c["bbox"][2] for c in region),
                max(c["bbox"][3] for c in region),
            ]

            equations.append({
                "pdf_page": page_number,
                "expression": text,
                "latex_candidate": to_latex(text),
                "baseline": round(
                    group["baseline"],
                    3,
                ),
                "bbox": bbox,
                "character_count": len(region),
                "recovered_symbols": recovered_symbols,
                "flags": sorted(set(flags)),
                "characters": region,
                "source_verified": False,
                "accuracy_verified": False,
            })

    return {
        "subject": "mathematics",
        "medium": "tamil",
        "pdf_page": page_number,
        "math_character_count": len(characters),
        "baseline_group_count": len(baseline_groups),
        "equation_candidate_count": len(equations),
        "equations": equations,
        "accuracy_verified": False,
        "ready_for_indexing": False,
    }


def test_coordinate_sorting():

    text = "nABpq()×="

    positions = [
        370.16,
        381.22,
        401.28,
        430.16,
        436.35,
        377.10,
        410.30,
        390.98,
        417.41,
    ]

    characters = [
        {
            "character": char,
            "x": position,
        }
        for char, position in zip(
            text,
            positions,
        )
    ]

    reconstructed = reconstruct_expression(
        characters
    )

    assert reconstructed == "n(A×B)=pq"

    assert validate_expression(
        reconstructed
    ) == []

    assert "unbalanced_brackets" in (
        validate_expression("n(A×B=pq")
    )

    print(
        "Coordinate sorting unit checks: PASSED"
    )

    print(
        "Reconstructed test:",
        reconstructed,
    )


def main():

    started_at = time.perf_counter()

    test_coordinate_sorting()

    files = list(
        RAW_DIR.glob("*Mathematics*.pdf")
    )

    if len(files) != 1:

        raise RuntimeError(
            "Expected exactly one mathematics PDF"
        )

    pdf_path = files[0]

    results = []

    print("\n" + "=" * 75)

    print("COORDINATE-BASED EQUATION RECONSTRUCTION")

    print("=" * 75)

    with pymupdf.open(pdf_path) as document:

        for index, page in enumerate(document):

            result = reconstruct_page(
                page,
                index + 1,
            )

            result["source"] = pdf_path.name

            results.append(result)

            print(
                f"PDF page {index + 1:2} | "
                f"Math characters: "
                f"{result['math_character_count']:4} | "
                f"Equation candidates: "
                f"{result['equation_candidate_count']:3}"
            )

    equations = [
        equation
        for page in results
        for equation in page["equations"]
    ]

    page_three = next(
        (
            page for page in results
            if page["pdf_page"] == 3
        ),
        None,
    )

    target_found = False

    if page_three:

        print("\n" + "=" * 75)

        print("PAGE 3 - RECONSTRUCTED EQUATIONS")

        print("=" * 75)

        for equation in page_three["equations"]:

            text = equation["expression"]

            print(
                "Expression:", text,
                "| Flags:", equation["flags"],
            )

            if text == "n(A×B)=pq":

                target_found = True

    report = {
        "source": pdf_path.name,

        "total_pages": len(results),

        "total_math_characters": sum(
            page["math_character_count"]
            for page in results
        ),

        "total_equation_candidates": len(
            equations
        ),

        "candidates_without_structural_flags": sum(
            not equation["flags"]
            for equation in equations
        ),

        "candidates_with_flags": sum(
            bool(equation["flags"])
            for equation in equations
        ),

        "flag_summary": dict(
            Counter(
                flag
                for equation in equations
                for flag in equation["flags"]
            )
        ),

        "target_equation_found_on_page_3": (
            target_found
        ),

        "source_verified_equations": 0,

        "ready_for_verified_indexing": 0,

        "processing_time_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    save_json(OUTPUT_PATH, results)

    save_json(REPORT_PATH, report)

    print("\n" + "=" * 75)

    print("EQUATION RECONSTRUCTION SUMMARY")

    print("=" * 75)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReconstructed equations:", OUTPUT_PATH)

    print("Reconstruction report:", REPORT_PATH)


if __name__ == "__main__":
    main()
