import json
import os
import time
import logging
import re

from dotenv import load_dotenv

from retrieval.retrieval_pipeline import (
    retrieve_context,
)

from generation.llm_client import (
    generate_completion,
)

from generation.relevance_gate import (
    validate_contexts,
)

from generation.prompt_builder import (
    build_messages,
    build_verification_messages,
    build_normalization_messages,
    build_tanglish_translation_messages,
    detect_response_language,
)

from generation.citation_validator import (
    parse_generated_answer,
    validate_citations,
    validate_answer_quality,
)


load_dotenv()

logger = logging.getLogger(__name__)


REFUSAL_MESSAGES = {
    "english": (
        "I could not find sufficient reliable "
        "information in the supplied Class 10 "
        "textbooks to answer this question."
    ),
    "tamil": (
        "இந்தக் கேள்விக்குப் பதிலளிக்க "
        "வழங்கப்பட்ட பத்தாம் வகுப்புப் "
        "பாடப்புத்தகங்களில் போதுமான "
        "நம்பகமான தகவல்கள் கிடைக்கவில்லை."
    ),
    "tanglish": (
        "Indha kelvikku badhil solla "
        "kodukkappatta 10th textbook-la "
        "pothumana reliable information "
        "kidaikkala."
    ),
}


def external_inference_allowed():

    return os.getenv(
        "ALLOW_EXTERNAL_TEXTBOOK_INFERENCE",
        "false",
    ).strip().lower() == "true"


def answer_question(
    query,
    subject=None,
    medium=None,
    chapter=None,
    response_language="auto",
):

    started_at = time.perf_counter()

    query = query.strip()

    if not query:

        raise ValueError(
            "Question cannot be empty"
        )

    language = (
        detect_response_language(query)
        if response_language == "auto"
        else response_language
    )

    if language not in REFUSAL_MESSAGES:

        raise ValueError(
            "Unsupported response language"
        )

    retrieval_latency = 0.0
    generation_latency = 0.0

    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    def finish(
        status,
        answer,
        reason,
        citations=None,
        model=None,
    ):

        result = {
            "status": status,
            "question": query,
            "answer": answer,
            "reason": reason,
            "response_language": language,
            "citations": citations or [],
            "model": model,
            "usage": usage,
            "latency": {
                "retrieval_seconds": (
                    retrieval_latency
                ),
                "generation_seconds": (
                    generation_latency
                ),
                "total_seconds": round(
                    time.perf_counter()
                    - started_at,
                    4,
                ),
            },
        }

        logger.info(
            "RAG completed | status=%s | "
            "reason=%s | latency=%s | tokens=%s",
            status,
            reason,
            result["latency"]["total_seconds"],
            usage["total_tokens"],
        )

        return result

    technical_messages = {
        "english": (
            "I could not generate a reliable answer "
            "right now. Please try again."
        ),
        "tamil": (
            "தற்போது நம்பகமான பதிலை உருவாக்க "
            "முடியவில்லை. மீண்டும் முயற்சிக்கவும்."
        ),
        "tanglish": (
            "Ippo nambagamaana badhil generate "
            "panna mudiyala. Marubadiyum try pannunga."
        ),
    }

    normalized_query = query
    normalization_latency = 0.0
    if detect_response_language(query) == "tanglish":
        if not external_inference_allowed():
            return finish("blocked", technical_messages[language], "external_inference_disabled")
        normalization_started = time.perf_counter()
        try:
            completion = generate_completion(build_normalization_messages(query), task="normalize")
            for key in usage:
                usage[key] += int(completion.get("usage", {}).get(key, 0) or 0)
            normalized_query = parse_task_text(completion, "normalized_question")
            if len(normalized_query) > 1000 or detect_response_language(normalized_query) != "english":
                raise ValueError("Invalid normalized question")
        except Exception as exc:
            generation_latency = round(time.perf_counter() - normalization_started, 4)
            logger.warning("Question normalization failed | type=%s", type(exc).__name__)
            return finish("error", technical_messages[language], "query_normalization_failed")
        normalization_latency = round(time.perf_counter() - normalization_started, 4)
        generation_latency = normalization_latency

    # Search the full eligible textbook collection.
    retrieval_started = time.perf_counter()
    try:
        retrieval = retrieve_context(
            query=normalized_query,
            subject=subject,
            medium=medium,
            chapter=chapter,
            verified_only=False,
            candidate_k=10,
            top_k=4,
        )

        retrieval_latency = retrieval[
            "latency"
        ]["total_seconds"]

        gate = validate_contexts(
            retrieval["contexts"],
            verified_only=False,
        )

    except Exception as exc:
        retrieval_latency = round(time.perf_counter() - retrieval_started, 4)
        logger.warning("Retrieval failed | error=%s", type(exc).__name__)
        return finish("error", technical_messages[language], "retrieval_failed")

    if not gate["accepted"]:

        return finish(
            status="refused",
            answer=REFUSAL_MESSAGES[language],
            reason=gate["reason"],
        )

    # Never send textbook content externally
    # unless explicitly enabled.
    if not external_inference_allowed():

        return finish(
            status="blocked",
            answer=(
                "External textbook inference "
                "is disabled by configuration."
            ),
            reason="external_inference_disabled",
        )

    grounding_language = language
    try:
        prompt = build_messages(
            query=normalized_query, contexts=gate["contexts"], response_language=grounding_language,
        )
    except (ValueError, TypeError, KeyError) as exc:
        logger.warning("Prompt construction failed | error=%s", type(exc).__name__)
        return finish("error", technical_messages[language], "prompt_failed")


    if language == "tanglish":
        prompt["messages"][0]["content"] += (
            "\nInterpret the original question even if it mixes English and "
            "romanized Tamil. Answer directly in natural spoken Tamil using Latin letters. "
            "Inspect all evidence, not just the first passage."
        )

    generation_started = time.perf_counter()

    last_reason = "generation_failed"
    last_model = None

    verification_enabled = os.getenv("ENABLE_SEMANTIC_VERIFICATION", "false").strip().lower() == "true"
    verification_feedback = ""
    max_attempts = 2
    retry_guidance = {
        "invalid_generation_format": "Return exactly status and paragraphs. Every answered paragraph needs text and a nonempty source_ids array. Refusal requires empty paragraphs.",
        "language_mismatch_tanglish": "Rewrite all prose as conversational romanized Tamil, not English. Use natural Tamil verbs and grammar.",
        "language_mismatch_tamil": "Write explanatory prose in Tamil script.",
        "language_mismatch_english": "Write explanatory prose in English.",
        "invalid_control_character": "Use Unicode math tags only, without backslashes or control characters.",
        "broken_math_command": "Rewrite equations using Unicode math tags, without LaTeX commands.",
        "unbalanced_math_tags": "Close every math tag and keep citations outside it.",
        "translation_mismatch": "Use சிறகுகள் for wings and கடற்பறவை for seagull, never கடல்மீன். Preserve source meaning.",
        "unformatted_math": "Wrap every equation and symbolic expression in Unicode math tags.",
        "missing_math_steps": "Use separate cited entries for given values, rule, working and result, with math tags.",
        "math_terminology_mismatch": "Use set or kanam for mathematical sets.",
        
        "missing_citations": "Supply nonempty source_ids for each paragraph, using only IDs that directly support its claims.",
        "unknown_citation_ids": "Use only citation IDs present in textbook_evidence.",
        "unexpected_script": "Remove unrelated scripts. Use the requested language and necessary Latin technical terms only.",
        "unwrapped_latex": "Write all equations inside Unicode <math> tags, never raw LaTeX commands.",
        "unbalanced_latex": "Close every LaTeX delimiter.",
    }

    for attempt in range(1, max_attempts + 1):

        messages = [
            dict(message)
            for message in prompt["messages"]
        ]

        if attempt > 1:

            messages[0]["content"] += (
                "\n\nRETRY INSTRUCTIONS:\n"
                "The previous response failed validation: "
                + last_reason
                + ".\n"
                "Re-read the supplied evidence. "
                "Return one complete valid JSON object. "
                "If answering, include valid source_ids in every paragraph. "
                "Keep the answer concise and finish the JSON. "
                "Do not invent facts or citations. "
                "If the evidence is genuinely insufficient, "
                "return insufficient_evidence."
            )
            messages[0]["content"] += "\n" + retry_guidance.get(last_reason, "")

        if verification_feedback:
            messages.append({"role": "user", "content": json.dumps({
                "audit_feedback": verification_feedback,
                "instruction": "Correct the previous issues using only the original evidence. Return the required answer JSON."
            }, ensure_ascii=False)})

        logger.info(
            "Generation attempt | attempt=%s/%s",
            attempt,
            max_attempts,
        )

        try:

            completion = generate_completion(
                messages,
                attempt=attempt,
            )

        except Exception as exc:

            last_reason = "generation_failed"

            logger.warning(
                "Generation request failed | "
                "attempt=%s | error=%s",
                attempt,
                type(exc).__name__,
            )

            status_code = getattr(exc, "status_code", None)
            if status_code == 429:
                last_reason = "provider_rate_limited"
                headers = getattr(getattr(exc, "response", None), "headers", {})
                try:
                    delay = float(headers.get("retry-after", "5"))
                except (TypeError, ValueError):
                    delay = 5.0
                if attempt < max_attempts and 0 <= delay <= 10:
                    time.sleep(max(1.0, delay))
                    continue
                break
            if status_code in (401, 403, 404):
                last_reason = "provider_configuration_error"
                break
            if status_code == 400:
                last_reason = "provider_bad_request"
            elif status_code is not None and status_code >= 500 and attempt < max_attempts:
                time.sleep(2)
            continue

        last_model = completion.get("model")

        for key in usage:

            usage[key] += int(
                completion.get("usage", {}).get(key, 0)
                or 0
            )

        finish_reason = completion.get("finish_reason")

        logger.info(
            "Generation result | attempt=%s | "
            "finish_reason=%s | tokens=%s",
            attempt,
            finish_reason,
            completion.get("usage", {}).get(
                "total_tokens", 0
            ),
        )

        if finish_reason != "stop":

            last_reason = "incomplete_generation"

            logger.warning(
                "Incomplete generation | "
                "attempt=%s | finish_reason=%s",
                attempt,
                finish_reason,
            )

            continue

        try:

            parsed = parse_generated_answer(
                completion["answer"]
            )

        except ValueError as exc:

            last_reason = "invalid_generation_format"

            logger.warning(
                "Invalid generation format | attempt=%s | detail=%s",
                attempt, str(exc),
            )

            continue

        if parsed["status"] != "answered":

            if attempt < max_attempts:

                last_reason = (
                    "insufficient_evidence: reconsider all "
                    "provided textbook passages. Interpret "
                    "the question across English, Tamil and "
                    "romanized Tamil when necessary. Evidence "
                    "may appear in any source, not only the "
                    "first source. A supported paraphrase or "
                    "mathematical deduction is acceptable. "
                    "Answer only if the evidence genuinely "
                    "supports the answer. Otherwise refuse."
                )

                logger.info(
                    "Reconsidering evidence | attempt=%s",
                    attempt,
                )

                continue

            generation_latency = round(
                normalization_latency + time.perf_counter() - generation_started,
                4,
            )

            return finish(
                status="refused",
                answer=REFUSAL_MESSAGES[language],
                reason="insufficient_evidence",
                model=last_model,
            )

        citation_result = validate_citations(
            answer=parsed["answer"],
            sources=prompt["sources"],
        )

        if not citation_result["valid"]:

            last_reason = citation_result["reason"]

            logger.warning(
                "Citation validation failed | "
                "attempt=%s | reason=%s",
                attempt,
                last_reason,
            )

            continue

        quality = validate_answer_quality(parsed["answer"], grounding_language, normalized_query, subject)
        if not quality["valid"]:
            last_reason = quality["reason"]
            logger.warning("Answer quality check failed | attempt=%s | reason=%s", attempt, last_reason)
            continue

        if verification_enabled:
            # Audit only validated candidates. At most two audit calls per request.
            try:
                audit = generate_completion(
                    build_verification_messages(query, parsed["answer"], prompt, language),
                    task="verify",
                )
                for key in usage:
                    usage[key] += int(audit.get("usage", {}).get(key, 0) or 0)
                verdict, feedback = parse_verification(audit)
            except Exception as exc:
                last_reason = ("provider_rate_limited" if getattr(exc, "status_code", None) == 429
                               else "semantic_verification_failed")
                logger.warning("Semantic verification unavailable | type=%s", type(exc).__name__)
                break
            logger.info("Semantic verification | attempt=%s | verdict=%s", attempt, verdict)
            if verdict != "supported":
                last_reason = "semantic_verification_rejected"
                verification_feedback = feedback
                continue

        else:
            logger.info("Semantic verification skipped | disabled by configuration")

        generation_latency = round(
            normalization_latency + time.perf_counter() - generation_started,
            4,
        )

        return finish(
            status="answered",
            answer=parsed["answer"],
            reason="citation_ids_valid",
            citations=citation_result["citations"],
            model=last_model,
        )

    generation_latency = round(
        normalization_latency + time.perf_counter() - generation_started,
        4,
    )

    return finish(
        status="error",
        answer=technical_messages[language],
        reason=last_reason,
        model=last_model,
    )


# Preserve explicit citation markers, formatted equations and numeric literals.
_MATH_PATTERN = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\[.*?\\\]|\\\(.*?\\\)", re.S)
_CITATION_PATTERN = re.compile(r"\[S\d+\]")


def translation_signature(text):
    return (
        _CITATION_PATTERN.findall(text),
        _MATH_PATTERN.findall(text),
        re.findall(r"\d+(?:\.\d+)?", _CITATION_PATTERN.sub("", text)),
    )


def translate_tanglish(answer, sources, query, subject, usage):
    reason = "translation_failed"
    model = None
    for attempt in (1, 2):
        messages = build_tanglish_translation_messages(answer)
        if attempt == 2:
            messages[0]["content"] += " Retry: preserve all citation markers, numbers and equations in their original order. Use natural Tanglish. Previous failure: " + reason + ". Preserve English entity names when unsure; do not change a bird into a fish."
        try:
            completion = generate_completion(messages, attempt=attempt, task="translate")
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            logger.warning("Tanglish translation request failed | attempt=%s | type=%s | status=%s", attempt, type(exc).__name__, code)
            if code in (401, 403, 404):
                return None, "provider_configuration_error", model
            if code == 429:
                reason = "provider_rate_limited"
                try:
                    delay = float(getattr(getattr(exc, "response", None), "headers", {}).get("retry-after", "5"))
                except (TypeError, ValueError):
                    delay = 5.0
                if attempt == 1 and 0 <= delay <= 10:
                    time.sleep(max(1.0, delay))
                    continue
                break
            reason = "translation_request_failed"
            if code is not None and code >= 500 and attempt == 1:
                time.sleep(2)
            continue
        model = completion.get("model") or model
        for key in usage:
            usage[key] += int(completion.get("usage", {}).get(key, 0) or 0)
        if completion.get("finish_reason") != "stop":
            reason = "incomplete_translation"
            continue
        try:
            translated = parse_task_text(completion, "translation")
        except ValueError:
            reason = "invalid_translation_format"
            continue
        if translation_signature(translated) != translation_signature(answer):
            reason = "translation_preservation_failed"
            continue
        citation = validate_citations(translated, sources)
        quality = validate_answer_quality(translated, "tanglish", query, subject)
        if not citation["valid"] or not quality["valid"]:
            reason = citation["reason"] if not citation["valid"] else quality["reason"]
            continue
        logger.info("Tanglish translation completed | attempt=%s", attempt)
        return translated, "citation_ids_valid", model
    logger.warning("Tanglish translation failed | reason=%s", reason)
    return None, reason, model


def parse_task_text(completion, key):
    if completion.get("finish_reason") != "stop":
        raise ValueError("Incomplete task output")
    data = json.loads(completion["answer"])
    if not isinstance(data, dict) or set(data) != {key}:
        raise ValueError("Unexpected task fields")
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Empty task output")
    return value.strip()


def parse_verification(completion):
    if completion.get("finish_reason") != "stop":
        raise ValueError("Incomplete semantic audit")
    data = json.loads(completion["answer"])
    if not isinstance(data, dict) or set(data) != {"verdict", "feedback"}:
        raise ValueError("Invalid semantic audit fields")
    verdict, feedback = data["verdict"], data["feedback"]
    if verdict not in ("supported", "revise") or not isinstance(feedback, str):
        raise ValueError("Invalid semantic audit verdict")
    if (verdict == "supported" and feedback.strip()) or (verdict == "revise" and not feedback.strip()):
        raise ValueError("Inconsistent semantic audit")
    return verdict, feedback.strip()[:1200]
