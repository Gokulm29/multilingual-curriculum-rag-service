
import time

from retrieval.vector_store import (
    dense_search,
    CURRICULUM_COLLECTION,
)

from retrieval.sparse_retriever import (
    sparse_search,
)


RRF_K = 60

DEFAULT_CANDIDATE_K = 10

DEFAULT_TOP_K = 5


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=RRF_K,
):

    if k <= 0:
        raise ValueError("RRF k must be positive")

    fused = {}

    ranked_lists = [
        ("dense", dense_results),
        ("sparse", sparse_results),
    ]

    for source, results in ranked_lists:

        for rank, result in enumerate(
            results,
            start=1,
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused:

                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "payload": result["payload"],
                    "rrf_score": 0.0,
                    "dense_score": None,
                    "sparse_score": None,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "retrieval_sources": [],
                }

            item = fused[chunk_id]

            item["rrf_score"] += (
                1.0 / (k + rank)
            )

            item[f"{source}_score"] = (
                result["score"]
            )

            item[f"{source}_rank"] = rank

            item["retrieval_sources"].append(
                source
            )

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"],
        ),
    )


def hybrid_search(
    query,
    collection_name=CURRICULUM_COLLECTION,
    top_k=DEFAULT_TOP_K,
    candidate_k=DEFAULT_CANDIDATE_K,
    subject=None,
    medium=None,
    chapter=None,
    verified_only=False,
):

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty")

    if top_k < 1:
        raise ValueError("top_k must be positive")

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be >= top_k"
        )

    started_at = time.perf_counter()

    filters = {
        "subject": subject,
        "medium": medium,
        "chapter": chapter,
        "verified_only": verified_only,
    }

    dense_started = time.perf_counter()

    dense_results = dense_search(
        query=query,
        collection_name=collection_name,
        top_k=candidate_k,
        **filters,
    )

    dense_latency = (
        time.perf_counter() - dense_started
    )

    sparse_started = time.perf_counter()

    sparse_results = sparse_search(
        query=query,
        collection_name=collection_name,
        top_k=candidate_k,
        **filters,
    )

    sparse_latency = (
        time.perf_counter() - sparse_started
    )

    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results,
    )

    results = fused_results[:top_k]

    return {
        "query": query,
        "collection": collection_name,
        "filters": filters,
        "dense_candidates": len(dense_results),
        "sparse_candidates": len(sparse_results),
        "fused_candidates": len(fused_results),
        "returned_results": len(results),
        "latency": {
            "dense_seconds": round(
                dense_latency,
                4,
            ),
            "sparse_seconds": round(
                sparse_latency,
                4,
            ),
            "total_seconds": round(
                time.perf_counter() - started_at,
                4,
            ),
        },
        "results": results,
    }
