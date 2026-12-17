
import unicodedata
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from retrieval.vector_store import (
    get_qdrant_client,
    CURRICULUM_COLLECTION,
)


MATH_SYMBOLS = set(
    "×÷±∈∉∪∩⊆⊂⊇∅≠≤≥∞=+-*/^<>"
)


def tokenize(text: str) -> list[str]:

    text = unicodedata.normalize(
        "NFC",
        text.casefold(),
    )

    tokens = []
    current = []

    for char in text:

        category = unicodedata.category(char)

        if category[0] in {"L", "M", "N"}:

            current.append(char)

        else:

            if current:

                tokens.append(
                    "".join(current)
                )

                current = []

            if char in MATH_SYMBOLS:
                tokens.append(char)

    if current:

        tokens.append(
            "".join(current)
        )

    return tokens


@lru_cache(maxsize=4)
def load_collection_documents(
    collection_name: str,
) -> list[dict]:

    client = get_qdrant_client()

    documents = []
    offset = None

    while True:

        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:

            payload = point.payload or {}

            if payload.get("text"):

                documents.append({
                    "chunk_id": str(point.id),
                    "payload": payload,
                })

        if next_offset is None:
            break

        offset = next_offset

    return documents


def clear_sparse_cache():

    load_collection_documents.cache_clear()


def filter_documents(
    documents,
    subject=None,
    medium=None,
    chapter=None,
    verified_only=False,
):

    filtered = []

    for document in documents:

        payload = document["payload"]

        if (
            subject is not None
            and payload.get("subject") != subject
        ):
            continue

        if (
            medium is not None
            and payload.get("medium") != medium
        ):
            continue

        if (
            chapter is not None
            and payload.get("chapter") != chapter
        ):
            continue

        if (
            verified_only
            and payload.get("accuracy_verified")
            is not True
        ):
            continue

        filtered.append(document)

    return filtered


def sparse_search(
    query,
    collection_name=CURRICULUM_COLLECTION,
    top_k=10,
    subject=None,
    medium=None,
    chapter=None,
    verified_only=False,
):

    if top_k < 1:
        raise ValueError("top_k must be positive")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    documents = load_collection_documents(
        collection_name
    )

    documents = filter_documents(
        documents,
        subject=subject,
        medium=medium,
        chapter=chapter,
        verified_only=verified_only,
    )

    if not documents:
        return []

    corpus = [
        tokenize(
            document["payload"]["text"]
        )
        for document in documents
    ]

    if not any(corpus):
        return []

    bm25 = BM25Okapi(corpus)

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = np.argsort(
        -scores,
        kind="stable",
    )

    results = []

    query_token_set = set(query_tokens)

    for index in ranked_indices:

        index = int(index)

        # Exclude documents with no lexical match.
        if not query_token_set.intersection(
            corpus[index]
        ):
            continue

        document = documents[index]

        results.append({
            "chunk_id": document["chunk_id"],
            "score": float(scores[index]),
            "payload": document["payload"],
        })

        if len(results) >= top_k:
            break

    return results
