
import re
import uuid


TARGET_CHUNK_SIZE = 800
MAX_CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


PROTECTED_CONTENT_TYPES = {
    "poem",
    "worked_example",
    "exercise",
}


POETRY_PATTERN = re.compile(
    r"(?im)^\s*(?:"
    r"poem|poetry|செய்யுள்|கவிதை"
    r")\s*$"
)


EXAMPLE_PATTERN = re.compile(
    r"(?im)^\s*(?:"
    r"example|worked example|"
    r"எடுத்துக்காட்டு|உதாரணம்"
    r")\s*[\d.:]*"
)


def should_preserve_page(page: dict) -> bool:
    """Avoid splitting potentially sensitive content."""

    subject = page["subject"]

    content_type = page.get(
        "content_type",
        "unknown",
    )

    text = page["text"]

    if subject == "mathematics":
        return True

    if content_type in PROTECTED_CONTENT_TYPES:
        return True

    # Unknown Tamil pages may contain poetry.
    if subject == "tamil" and content_type in {
        "unknown",
        "mixed",
    }:
        return True

    if POETRY_PATTERN.search(text):
        return True

    if EXAMPLE_PATTERN.search(text):
        return True

    return False


def split_paragraphs(text: str) -> list[str]:
    """Split only at paragraph boundaries."""

    paragraphs = re.split(
        r"\n\s*\n",
        text.strip(),
    )

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def get_overlap(
    paragraphs: list[str],
    next_paragraph: str,
) -> list[str]:
    """Retain complete paragraphs within overlap budget."""

    overlap = []

    for paragraph in reversed(paragraphs):

        candidate = [paragraph] + overlap

        overlap_length = len(
            "\n\n".join(candidate)
        )

        combined_length = len(
            "\n\n".join(
                candidate + [next_paragraph]
            )
        )

        if (
            overlap_length > CHUNK_OVERLAP
            or combined_length > MAX_CHUNK_SIZE
        ):
            break

        overlap = candidate

    return overlap


def chunk_paragraphs(text: str) -> list[str]:

    paragraphs = split_paragraphs(text)

    chunks = []
    current = []

    for paragraph in paragraphs:

        candidate = "\n\n".join(
            current + [paragraph]
        )

        current_length = len(
            "\n\n".join(current)
        )

        if current and (
            len(candidate) > MAX_CHUNK_SIZE
            or current_length >= TARGET_CHUNK_SIZE
        ):

            chunks.append(
                "\n\n".join(current)
            )

            current = get_overlap(
                current,
                paragraph,
            )

        current.append(paragraph)

    if current:

        chunks.append(
            "\n\n".join(current)
        )

    return chunks


def generate_chunk_id(
    page: dict,
    chunk_index: int,
    text: str,
) -> str:

    identity = (
        f"{page['page_id']}:"
        f"{chunk_index}:"
        f"{text}"
    )

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            identity,
        )
    )


def create_chunk(
    page: dict,
    text: str,
    chunk_index: int,
    strategy: str,
) -> dict:

    return {
        "chunk_id": generate_chunk_id(
            page,
            chunk_index,
            text,
        ),
        "page_id": page["page_id"],
        "chunk_index": chunk_index,
        "text": text,
        "character_count": len(text),
        "word_count": len(text.split()),
        "chunking_strategy": strategy,
        "oversized": len(text) > MAX_CHUNK_SIZE,
        "metadata": {
            "source": page["source"],
            "subject": page["subject"],
            "standard": page["standard"],
            "medium": page["medium"],
            "language": page["language"],
            "chapter": page.get("chapter"),
            "section": page.get("section"),
            "content_type": page.get(
                "content_type",
                "unknown",
            ),
            "pdf_page": page["pdf_page"],
            "printed_page": page.get(
                "printed_page"
            ),
            "page_number": page.get(
                "printed_page"
            ),
            "extraction_method": page.get(
                "extraction_method"
            ),
            "verification_status": page.get(
                "verification_status"
            ),
            "accuracy_verified": page.get(
                "accuracy_verified",
                False,
            ),
            "ready_for_indexing": page.get(
                "ready_for_indexing",
                False,
            ),
        },
    }


def chunk_page(page: dict) -> list[dict]:

    text = page.get("text", "").strip()

    if not text:
        return []

    if should_preserve_page(page):

        segments = [text]
        strategy = "protected_page"

    else:

        segments = chunk_paragraphs(text)
        strategy = "paragraph_based"

    return [
        create_chunk(
            page=page,
            text=segment,
            chunk_index=index,
            strategy=strategy,
        )
        for index, segment in enumerate(
            segments,
            start=1,
        )
    ]


def chunk_dataset(
    pages: list[dict],
) -> list[dict]:

    chunks = []

    for page in pages:

        chunks.extend(
            chunk_page(page)
        )

    return chunks
