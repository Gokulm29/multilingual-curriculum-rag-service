
import os
from functools import lru_cache

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from retrieval.embedding_model import (
    EMBEDDING_DIMENSION,
    embed_documents,
    embed_query,
)


load_dotenv()

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6335",
)

DEVELOPMENT_COLLECTION = os.getenv(
    "QDRANT_DEVELOPMENT_COLLECTION",
    "curriculum_development",
)

VERIFIED_COLLECTION = os.getenv(
    "QDRANT_VERIFIED_COLLECTION",
    "curriculum_verified",
)

UPSERT_BATCH_SIZE = 16


@lru_cache(maxsize=1)
def get_qdrant_client():

    return QdrantClient(
        url=QDRANT_URL,
        timeout=60,
    )


def create_collection(collection_name):

    client = get_qdrant_client()

    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=models.Distance.COSINE,
            ),
        )

    info = client.get_collection(collection_name)
    config = info.config.params.vectors

    if (
        not isinstance(config, models.VectorParams)
        or config.size != EMBEDDING_DIMENSION
        or config.distance != models.Distance.COSINE
    ):
        raise ValueError(
            "Incompatible collection configuration"
        )

    keyword_fields = [
        "subject",
        "medium",
        "language",
        "chapter",
        "section",
        "content_type",
        "verification_status",
        "source",
        "parent_id",
    ]

    for field in keyword_fields:

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )

    for field in [
        "standard",
        "pdf_page",
        "printed_page",
    ]:

        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.INTEGER,
            wait=True,
        )

    client.create_payload_index(
        collection_name=collection_name,
        field_name="accuracy_verified",
        field_schema=models.PayloadSchemaType.BOOL,
        wait=True,
    )

    print(f"Collection ready: {collection_name}")


def index_chunks(collection_name, chunks):

    client = get_qdrant_client()

    if not chunks:
        raise ValueError("No chunks to index")

    if collection_name == VERIFIED_COLLECTION:

        for chunk in chunks:

            metadata = chunk["metadata"]

            if (
                metadata.get("accuracy_verified") is not True
                or metadata.get("ready_for_indexing") is not True
            ):
                raise ValueError(
                    "Unverified content cannot enter "
                    "the verified collection"
                )

    create_collection(collection_name)

    indexed_count = 0

    for start in range(
        0,
        len(chunks),
        UPSERT_BATCH_SIZE,
    ):

        batch = chunks[
            start:start + UPSERT_BATCH_SIZE
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        vectors = embed_documents(texts)

        points = []

        for chunk, vector in zip(batch, vectors):

            payload = {
                **chunk["metadata"],
                "chunk_id": chunk["chunk_id"],
                "parent_id": chunk["parent_id"],
                "child_index": chunk["child_index"],
                "total_children": chunk["total_children"],
                "text": chunk["text"],
                "parent_text": chunk["parent_text"],
                "token_count": chunk["token_count"],
            }

            points.append(
                models.PointStruct(
                    id=chunk["chunk_id"],
                    vector=vector.tolist(),
                    payload=payload,
                )
            )

        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

        indexed_count += len(points)

        print(
            f"Indexed {indexed_count}/{len(chunks)} "
            f"chunks into {collection_name}"
        )

    return indexed_count


def build_filter(
    subject=None,
    medium=None,
    chapter=None,
    verified_only=False,
):

    conditions = []

    filters = {
        "subject": subject,
        "medium": medium,
        "chapter": chapter,
    }

    for field, value in filters.items():

        if value is not None:

            conditions.append(
                models.FieldCondition(
                    key=field,
                    match=models.MatchValue(
                        value=value,
                    ),
                )
            )

    if verified_only:

        conditions.append(
            models.FieldCondition(
                key="accuracy_verified",
                match=models.MatchValue(
                    value=True,
                ),
            )
        )

    if not conditions:
        return None

    return models.Filter(
        must=conditions,
    )


def dense_search(
    query,
    collection_name=VERIFIED_COLLECTION,
    top_k=5,
    subject=None,
    medium=None,
    chapter=None,
    verified_only=True,
):

    if top_k < 1:
        raise ValueError("top_k must be positive")

    client = get_qdrant_client()

    query_vector = embed_query(query)

    query_filter = build_filter(
        subject=subject,
        medium=medium,
        chapter=chapter,
        verified_only=verified_only,
    )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "chunk_id": str(point.id),
            "score": float(point.score),
            "payload": point.payload or {},
        }
        for point in response.points
    ]


def get_collection_count(collection_name):

    client = get_qdrant_client()

    result = client.count(
        collection_name=collection_name,
        exact=True,
    )

    return result.count
