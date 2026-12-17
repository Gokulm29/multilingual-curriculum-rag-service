
import os
import math

from dotenv import load_dotenv


load_dotenv()

MIN_RELEVANCE_SCORE = float(
    os.getenv(
        "RERANKER_MIN_SCORE",
        "-6.0",
    )
)


def validate_contexts(
    contexts,
    verified_only=True,
):

    if not contexts:

        return {
            "accepted": False,
            "reason": "no_context",
            "best_score": None,
            "contexts": [],
        }

    accepted_contexts = []

    for context in contexts:

        score = context.get(
            "reranker_score"
        )

        metadata = context.get(
            "metadata", {}
        )

        if score is None:
            continue

        if not math.isfinite(score):
            continue

        if score < MIN_RELEVANCE_SCORE:
            continue

        if not context.get("text", "").strip():
            continue

        if verified_only:

            if (
                metadata.get("accuracy_verified")
                is not True
            ):
                continue

            if not metadata.get("chapter"):
                continue

            if not metadata.get("printed_page"):
                continue

        accepted_contexts.append(
            context
        )

    if not accepted_contexts:

        return {
            "accepted": False,
            "reason": "insufficient_relevant_evidence",
            "best_score": None,
            "contexts": [],
        }

    best_score = max(
        context["reranker_score"]
        for context in accepted_contexts
    )

    return {
        "accepted": True,
        "reason": "passed_initial_gate",
        "best_score": best_score,
        "contexts": accepted_contexts,
    }
