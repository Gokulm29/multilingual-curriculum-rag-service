
import json
import sys
import unicodedata
from pathlib import Path
from collections import Counter


sys.stdout.reconfigure(encoding="utf-8")

INPUT_PATH = Path(
    "data/processed/all_cleaned_pages.json"
)


def main():

    records = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    counts = Counter()
    examples = {}

    print("=" * 65)
    print("CONTROL CHARACTER INSPECTION")
    print("=" * 65)

    for record in records:

        if record["subject"] != "english":
            continue

        text = record["text"]

        for position, char in enumerate(text):

            if (
                unicodedata.category(char) == "Cc"
                and char not in "\n\r\t"
            ):

                code = f"U+{ord(char):04X}"

                counts[code] += 1

                context = text[
                    max(0, position - 35):
                    position + 36
                ]

                examples.setdefault(code, [])

                if len(examples[code]) < 3:

                    examples[code].append({
                        "pdf_page": record["pdf_page"],
                        "context": repr(context),
                    })

    for code, count in counts.items():

        print("\nUnicode:", code)
        print("Occurrences:", count)

        for example in examples[code]:

            print(
                "PDF page:",
                example["pdf_page"],
            )

            print(
                "Context:",
                example["context"],
            )

    print("\n" + "=" * 65)

    print(
        "Unique control character types:",
        len(counts),
    )

    print(
        "Total control characters:",
        sum(counts.values()),
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
