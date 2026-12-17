
from pathlib import Path

import pymupdf


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"


def inspect_dataset():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("ERROR: No PDF files found.")
        return

    total_pages = 0

    print("=" * 70)
    print("COMPANY DATASET INSPECTION")
    print("=" * 70)

    for pdf_path in pdf_files:

        print(f"\nFile: {pdf_path.name}")

        try:
            with pymupdf.open(pdf_path) as document:

                page_count = len(document)
                total_pages += page_count

                print(f"Total pages: {page_count}")
                print(
                    f"File size: "
                    f"{pdf_path.stat().st_size / (1024 ** 2):.2f} MB"
                )

                text_pages = 0
                low_text_pages = 0
                tamil_characters = 0
                replacement_characters = 0
                private_use_characters = 0

                for page in document:

                    text = page.get_text("text")

                    if len(text.strip()) >= 50:
                        text_pages += 1
                    else:
                        low_text_pages += 1

                    tamil_characters += sum(
                        "\u0B80" <= char <= "\u0BFF"
                        for char in text
                    )

                    replacement_characters += text.count("\uFFFD")

                    private_use_characters += sum(
                        "\uE000" <= char <= "\uF8FF"
                        for char in text
                    )

                print(f"Native text pages: {text_pages}")
                print(f"Low text pages: {low_text_pages}")
                print(f"Tamil characters: {tamil_characters}")
                print(f"Replacement characters: {replacement_characters}")
                print(f"Private-use characters: {private_use_characters}")
                print("PDF status: READABLE")

        except Exception as error:
            print(f"PDF status: FAILED - {error}")

    print("\n" + "=" * 70)
    print(f"Total PDF files: {len(pdf_files)}")
    print(f"Total dataset pages: {total_pages}")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
