
import os
import time
import logging
from functools import lru_cache

from dotenv import load_dotenv
from groq import Groq


load_dotenv()

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b",
)

TEMPERATURE = float(
    os.getenv("LLM_TEMPERATURE", "0")
)

MAX_TOKENS = int(
    os.getenv("LLM_MAX_TOKENS", "2048")
)

TIMEOUT = float(
    os.getenv("LLM_TIMEOUT", "30")
)


@lru_cache(maxsize=1)
def get_llm_client():

    api_key = os.getenv(
        "GROQ_API_KEY", ""
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing in .env"
        )

    return Groq(
        api_key=api_key,
        timeout=TIMEOUT,
        max_retries=0,
    )


ANSWER_SCHEMA = {'type': 'object', 'properties': {'status': {'type': 'string', 'enum': ['answered', 'insufficient_evidence']}, 'paragraphs': {'type': 'array', 'items': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'source_ids': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['text', 'source_ids'], 'additionalProperties': False}}}, 'required': ['status', 'paragraphs'], 'additionalProperties': False}


def generate_completion(messages, attempt=1, task="answer"):
    if task not in {"answer", "normalize", "translate", "verify"}:
        raise ValueError("Unknown generation task")

    started_at = time.perf_counter()

    try:
        client = get_llm_client()

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_completion_tokens=(
                MAX_TOKENS
                if attempt == 1
                else max(MAX_TOKENS, 4096)
            ),
            response_format=({"type": "json_schema", "json_schema": {"name": "curriculum_answer", "strict": True, "schema": ANSWER_SCHEMA}} if MODEL_NAME in ("openai/gpt-oss-20b", "openai/gpt-oss-120b") and attempt == 1 and task == "answer" else {"type": "json_object"}),
            reasoning_effort="medium" if task != "answer" and MODEL_NAME.startswith("openai/gpt-oss-") else "low",
        )

    except Exception as exc:

        logger.error(
            "LLM request failed | type=%s | status=%s",
            type(exc).__name__, getattr(exc, "status_code", None),
        )

        raise

    if not response.choices:

        raise RuntimeError(
            "LLM returned no choices"
        )

    choice = response.choices[0]

    content = choice.message.content
    if content is not None and not isinstance(content, str):
        raise RuntimeError("Unexpected LLM content type")
    answer = (content or "").strip()

    usage = response.usage

    result = {
        "model": response.model,
        "answer": answer,
        "finish_reason": choice.finish_reason,
        "usage": {
            "prompt_tokens": (
                (usage.prompt_tokens or 0)
                if usage else 0
            ),
            "completion_tokens": (
                (usage.completion_tokens or 0)
                if usage else 0
            ),
            "total_tokens": (
                (usage.total_tokens or 0)
                if usage else 0
            ),
        },
        "generation_seconds": round(
            time.perf_counter() - started_at,
            4,
        ),
    }

    logger.info(
        "LLM completed | model=%s | "
        "tokens=%s | latency=%s",
        result["model"],
        result["usage"]["total_tokens"],
        result["generation_seconds"],
    )

    return result
