
import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)

MODEL_NAME = "intfloat/multilingual-e5-small"

EMBEDDING_DIMENSION = 384

MAX_SEQUENCE_LENGTH = 512

BATCH_SIZE = 8

DEVICE = "cpu"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:

    logger.info(
        "Loading embedding model: %s",
        MODEL_NAME,
    )

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE,
        trust_remote_code=False,
    )

    model.max_seq_length = MAX_SEQUENCE_LENGTH

    dimension = (
        model.get_embedding_dimension()
    )

    if dimension != EMBEDDING_DIMENSION:

        raise ValueError(
            f"Unexpected embedding dimension: "
            f"{dimension}"
        )

    return model


def count_tokens(
    text: str,
    prefix: str = "passage: ",
) -> int:

    model = get_embedding_model()

    encoded = model.tokenizer(
        prefix + text,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )

    return len(encoded["input_ids"])


def embed_documents(
    texts: list[str],
) -> np.ndarray:

    if not texts:

        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

    model = get_embedding_model()

    for index, text in enumerate(texts):

        if not text.strip():

            raise ValueError(
                f"Empty document at index {index}"
            )

        token_count = count_tokens(text)

        if token_count > MAX_SEQUENCE_LENGTH:

            raise ValueError(
                f"Document {index} contains "
                f"{token_count} tokens. "
                f"Maximum allowed: "
                f"{MAX_SEQUENCE_LENGTH}"
            )

    passages = [
        "passage: " + text
        for text in texts
    ]

    embeddings = model.encode(
        passages,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:

    query = query.strip()

    if not query:

        raise ValueError("Query cannot be empty")

    token_count = count_tokens(
        query,
        prefix="query: ",
    )

    if token_count > MAX_SEQUENCE_LENGTH:

        raise ValueError(
            "Query exceeds embedding token limit"
        )

    model = get_embedding_model()

    embedding = model.encode(
        "query: " + query,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embedding.astype(np.float32)
