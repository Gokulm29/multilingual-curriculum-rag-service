
import json
import sys
from pathlib import Path

from ingestion.pdf_parser import extract_subject_page


sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

SUBJECTS = {
    "english": "Class_10_English_*.pdf",
    "tamil": "Class_10_Tamil_*.pdf",
    "mathematics": "Class_10_Mathematics_*.pdf",
}


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for subject, pattern in SUBJECTS.items():

        pdf_path = next(DATA_DIR.glob(pattern))

        print("\n" + "=" * 60)
        print(f"Subject: {subject.upper()}")
        print(f"PDF: {pdf_path.name}")

        result = extract_subject_page(
            pdf_path=pdf_path,
            page_number=1,
            subject=subject,
        )

        results.append(result)

        output_path = (
            OUTPUT_DIR / f"{subject}_sample.txt"
        )

        output_path.write_text(
            result["text"],
            encoding="utf-8",
        )

        print("Method:", result["extraction_method"])
        print("Layout:", result["layout"])
        print("Quality:", result["selected_quality"])
        print("Blocks:", result["block_count"])
        print("Ordered blocks:", result["ordered_block_count"])
        print("OCR error:", result["ocr_error"])
        print("Time:", result["processing_time_seconds"])
        print("Saved:", output_path)

    json_path = OUTPUT_DIR / "extraction_samples.json"

    json_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\nTotal extracted pages:", len(results))
    print("Results saved:", json_path)


if __name__ == "__main__":
    main()
