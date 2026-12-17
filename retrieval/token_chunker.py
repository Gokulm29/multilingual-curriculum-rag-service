
import re
import uuid

from retrieval.embedding_model import (
    count_tokens,
    MAX_SEQUENCE_LENGTH,
)


TARGET_TOKENS = 450


def split_text_by_tokens(text: str) -> list[str]:
    """
    Split oversized text without silent truncation.

    Prefer paragraph boundaries, then line
    boundaries, then whitespace boundaries.
    """

    if count_tokens(text) <= MAX_SEQUENCE_LENGTH:
        return [text]

    for pattern in [
        r"\n\s*\n",
        r"\n",
        r"\s+",
    ]:

        parts = [
            part for part in re.split(pattern, text)
            if part.strip()
        ]

        if len(parts) <= 1:
            continue

        separator = (
            "\n\n" if pattern == r"\n\s*\n"
            else "\n" if pattern == r"\n"
            else " "
        )

        segments = []
        current = ""

        for part in parts:

            if count_tokens(part) > MAX_SEQUENCE_LENGTH:

                if current:
                    segments.append(current)
                    current = ""

                segments.extend(
                    split_text_by_tokens(part)
                )

                continue

            candidate = (
                current + separator + part
                if current else part
            )

            if (
                current
                and count_tokens(candidate) > TARGET_TOKENS
            ):

                segments.append(current)
                current = part

            else:

                current = candidate

        if current:
            segments.append(current)

        if all(
            count_tokens(segment) <= MAX_SEQUENCE_LENGTH
            for segment in segments
        ):
            return segments

    raise ValueError(
        "Unable to split oversized text safely. "
        "Manual review required."
    )


def generate_child_id(
    parent_id: str,
    child_index: int,
    text: str,
) -> str:

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{parent_id}:{child_index}:{text}",
        )
    )


def create_embedding_chunks(
    parent_chunks: list[dict],
) -> list[dict]:

    embedding_chunks = []

    for parent in parent_chunks:

        parent_text = parent["text"]

        parent_tokens = count_tokens(
            parent_text
        )

        segments = split_text_by_tokens(
            parent_text
        )

        for index, text in enumerate(
            segments,
            start=1,
        ):

            token_count = count_tokens(text)

            if token_count > MAX_SEQUENCE_LENGTH:

                raise ValueError(
                    "Child chunk exceeds token limit"
                )

            child = {
                "chunk_id": generate_child_id(
                    parent["chunk_id"],
                    index,
                    text,
                ),
                "parent_id": parent["chunk_id"],
                "child_index": index,
                "total_children": len(segments),
                "text": text,
                "parent_text": parent_text,
                "token_count": token_count,
                "parent_token_count": parent_tokens,
                "character_count": len(text),
                "is_split": len(segments) > 1,
                "metadata": dict(
                    parent["metadata"]
                ),
            }

            embedding_chunks.append(child)

    return embedding_chunks
