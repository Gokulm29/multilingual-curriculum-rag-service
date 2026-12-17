
import time

from retrieval.hybrid_retriever import (
    hybrid_search,
)

from retrieval.reranker import (
    rerank_results,
    recover_parent_contexts,
)

from retrieval.vector_store import (
    DEVELOPMENT_COLLECTION,
    VERIFIED_COLLECTION,
)


DEFAULT_CANDIDATE_K = 10

DEFAULT_CONTEXT_K = 4


def retrieve_context(
    query,
    subject=None,
    medium=None,
    chapter=None,
    verified_only=True,
    candidate_k=DEFAULT_CANDIDATE_K,
    top_k=DEFAULT_CONTEXT_K,
):

    if top_k < 1:

        raise ValueError(
            "top_k must be positive"
        )

    if candidate_k < top_k:

        raise ValueError(
            "candidate_k must be >= top_k"
        )

    started_at = time.perf_counter()

    collection_name = (
        VERIFIED_COLLECTION
        if verified_only
        else DEVELOPMENT_COLLECTION
    )

    hybrid_response = hybrid_search(
        query=query,
        collection_name=collection_name,
        subject=subject,
        medium=medium,
        chapter=chapter,
        verified_only=verified_only,
        candidate_k=candidate_k,
        top_k=candidate_k,
    )

    reranked_response = rerank_results(
        query=query,
        candidates=hybrid_response["results"],
    )

    contexts = recover_parent_contexts(
        ranked_results=(
            reranked_response["results"]
        ),
        top_k=top_k,
    )

    if verified_only:

        if any(
            context["metadata"].get(
                "accuracy_verified"
            ) is not True
            for context in contexts
        ):

            raise ValueError(
                "Unverified context detected"
            )

    return {
        "query": query,
        "collection": collection_name,
        "verified_only": verified_only,
        "filters": {
            "subject": subject,
            "medium": medium,
            "chapter": chapter,
        },
        "dense_candidates":
            hybrid_response["dense_candidates"],
        "sparse_candidates":
            hybrid_response["sparse_candidates"],
        "hybrid_candidates":
            hybrid_response["returned_results"],
        "reranked_candidates": len(
            reranked_response["results"]
        ),
        "removed_noise":
            reranked_response["removed_noise"],
        "returned_contexts": len(contexts),
        "has_context": bool(contexts),
        "relevance_validated": False,
        "latency": {
            "hybrid_seconds":
                hybrid_response["latency"][
                    "total_seconds"
                ],
            "reranking_seconds":
                reranked_response[
                    "reranking_seconds"
                ],
            "total_seconds": round(
                time.perf_counter() - started_at,
                4,
            ),
        },
        "contexts": contexts,
    }
