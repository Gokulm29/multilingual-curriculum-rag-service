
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

        if not isinstance(metadata, dict):
            continue
        if not metadata.get("source") or not metadata.get("chapter"):
            continue
        if any(type(metadata.get(k)) is not int or metadata[k] <= 0
               for k in ("printed_page", "pdf_page")):
            continue
        reviewed = metadata.get("accuracy_verified") is True
        if not reviewed and (verified_only or
                metadata.get("verification_status") != "automatic_checks_only"):
            continue
        if any((ord(c) < 32 and c not in "\n\r\t") or c == "\ufffd"
               or 0xE000 <= ord(c) <= 0xF8FF for c in context["text"]):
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
