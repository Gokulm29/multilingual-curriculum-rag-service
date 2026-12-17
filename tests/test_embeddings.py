
import json
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np

from retrieval.embedding_model import (
    get_embedding_model,
    embed_documents,
    embed_query,
    count_tokens,
    MAX_SEQUENCE_LENGTH,
)


sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data/processed")


def main():

    print("=" * 65)
    print("MULTILINGUAL EMBEDDING MODEL TEST")
    print("=" * 65)

    started_at = time.perf_counter()

    model = get_embedding_model()

    print(
        "\nModel dimension:",
        model.get_sentence_embedding_dimension(),
    )

    print("Device:", model.device)

    print(
        "Model loading time:",
        round(
            time.perf_counter() - started_at,
            3,
        ),
        "seconds",
    )

    # Synthetic examples for multilingual testing.
    documents = [
        "The young seagull was afraid to fly.",
        "இளம் கடற்பறவை பறப்பதற்கு அஞ்சியது.",
        "இரு கணங்களின் கார்டீசியன் பெருக்கல்.",
    ]

    queries = [
        "Why was the young seagull afraid?",
        "கடற்பறவை ஏன் பறக்க அஞ்சியது?",
        "seagull yen parakka bayapattathu?",
        "What is Cartesian product?",
    ]

    started_at = time.perf_counter()

    embeddings = embed_documents(documents)

    print(
        "\nDocument embedding shape:",
        embeddings.shape,
    )

    print(
        "Embedding time:",
        round(
            time.perf_counter() - started_at,
            3,
        ),
        "seconds",
    )

    print(
        "Vector norms:",
        np.linalg.norm(
            embeddings,
            axis=1,
        ),
    )

    print("\nMULTILINGUAL SIMILARITY TEST")

    for query in queries:

        query_embedding = embed_query(query)

        scores = embeddings @ query_embedding

        ranked = np.argsort(scores)[::-1]

        print("\nQuery:", query)

        for index in ranked:

            print(
                f"Score: {scores[index]:.4f} | "
                f"{documents[index]}"
            )

    print("\n" + "=" * 65)
    print("DATASET TOKEN LIMIT AUDIT")
    print("=" * 65)

    chunks = json.loads(
        (
            DATA_DIR / "development_chunks.json"
        ).read_text(encoding="utf-8")
    )

    token_counts = []
    oversized = []

    for chunk in chunks:

        tokens = count_tokens(
            chunk["text"]
        )

        token_counts.append(tokens)

        if tokens > MAX_SEQUENCE_LENGTH:

            oversized.append({
                "chunk_id": chunk["chunk_id"],
                "subject": chunk["metadata"]["subject"],
                "pdf_page": chunk["metadata"]["pdf_page"],
                "characters": chunk["character_count"],
                "tokens": tokens,
                "strategy": chunk["chunking_strategy"],
            })

    report = {
        "total_chunks": len(chunks),
        "maximum_allowed_tokens": MAX_SEQUENCE_LENGTH,
        "minimum_tokens": min(token_counts, default=0),
        "maximum_tokens": max(token_counts, default=0),
        "average_tokens": (
            round(
                sum(token_counts) / len(token_counts),
                2,
            )
            if token_counts else 0
        ),
        "within_token_limit": (
            len(chunks) - len(oversized)
        ),
        "exceeds_token_limit": len(oversized),
        "oversized_by_subject": dict(
            Counter(
                item["subject"]
                for item in oversized
            )
        ),
        "oversized_chunks": oversized,
    }

    output_path = (
        DATA_DIR / "embedding_token_report.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "oversized_chunks"
            },
            ensure_ascii=False,
            indent=4,
        )
    )

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    main()
