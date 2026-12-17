
import logging
import re
import time
from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder


logger = logging.getLogger(__name__)


MODEL_NAME = (
    "cross-encoder/"
    "mmarco-mMiniLMv2-L12-H384-v1"
)

DEVICE = "cpu"

MAX_SEQUENCE_LENGTH = 512

BATCH_SIZE = 4


FOOTER_PATTERN = re.compile(
    r"(?im)^.*\.indd\s*\d*\s*$"
)

DATE_TIME_PATTERN = re.compile(
    r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}"
    r"(?:\s+\d{1,2}:\d{2}:\d{2})?"
)


@lru_cache(maxsize=1)
def get_reranker():

    logger.info(
        "Loading reranker: %s",
        MODEL_NAME,
    )

    return CrossEncoder(
        MODEL_NAME,
        device=DEVICE,
        max_length=MAX_SEQUENCE_LENGTH,
        trust_remote_code=False,
    )


def is_noise_chunk(text):

    text = text.strip()

    if not text:
        return True

    if ".indd" not in text.casefold():
        return False

    remaining = FOOTER_PATTERN.sub(
        "",
        text,
    )

    remaining = DATE_TIME_PATTERN.sub(
        "",
        remaining,
    )

    # Reject only standalone printing artifacts.
    return not any(
        char.isalpha()
        for char in remaining
    )


def rerank_results(
    query,
    candidates,
):

    query = query.strip()

    if not query:
        raise ValueError(
            "Query cannot be empty"
        )

    started_at = time.perf_counter()

    valid_candidates = []

    for candidate in candidates:

        payload = candidate["payload"]

        text = payload.get("text", "")

        if is_noise_chunk(text):
            continue

        valid_candidates.append(
            candidate
        )

    removed_noise = (
        len(candidates)
        - len(valid_candidates)
    )

    if not valid_candidates:

        return {
            "results": [],
            "removed_noise": removed_noise,
            "reranking_seconds": 0.0,
        }

    model = get_reranker()

    pairs = [
        (
            query,
            candidate["payload"]["text"],
        )
        for candidate in valid_candidates
    ]

    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    scores = np.asarray(
        scores
    ).reshape(-1)

    if len(scores) != len(valid_candidates):

        raise ValueError(
            "Unexpected reranker score count"
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Invalid reranker scores"
        )

    ranked = []

    for candidate, score in zip(
        valid_candidates,
        scores,
    ):

        ranked.append({
            **candidate,
            "reranker_score": float(score),
        })

    ranked.sort(
        key=lambda item: (
            -item["reranker_score"],
            -item["rrf_score"],
            item["chunk_id"],
        )
    )

    for rank, item in enumerate(
        ranked,
        start=1,
    ):

        item["reranker_rank"] = rank

    return {
        "results": ranked,
        "removed_noise": removed_noise,
        "reranking_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }


def recover_parent_contexts(
    ranked_results,
    top_k=4,
):

    if top_k < 1:

        raise ValueError(
            "top_k must be positive"
        )

    contexts = []

    seen_parent_ids = set()

    for result in ranked_results:

        payload = result["payload"]

        parent_id = payload.get(
            "parent_id",
            result["chunk_id"],
        )

        if parent_id in seen_parent_ids:
            continue

        parent_text = payload.get(
            "parent_text",
            payload.get("text", ""),
        )

        if is_noise_chunk(parent_text):
            continue

        seen_parent_ids.add(
            parent_id
        )

        contexts.append({
            "parent_id": parent_id,
            "matched_chunk_id":
                result["chunk_id"],
            "matched_text":
                payload["text"],
            "text": parent_text,
            "reranker_score":
                result["reranker_score"],
            "rrf_score":
                result["rrf_score"],
            "dense_score":
                result["dense_score"],
            "sparse_score":
                result["sparse_score"],
            "metadata": {
                "source":
                    payload.get("source"),
                "subject":
                    payload.get("subject"),
                "medium":
                    payload.get("medium"),
                "language":
                    payload.get("language"),
                "standard":
                    payload.get("standard"),
                "chapter":
                    payload.get("chapter"),
                "section":
                    payload.get("section"),
                "content_type":
                    payload.get("content_type"),
                "pdf_page":
                    payload.get("pdf_page"),
                "printed_page":
                    payload.get("printed_page"),
                "page_number":
                    payload.get("page_number"),
                "accuracy_verified":
                    payload.get(
                        "accuracy_verified",
                        False,
                    ),
                "verification_status":
                    payload.get(
                        "verification_status"
                    ),
            },
        })

        if len(contexts) >= top_k:
            break

    return contexts
