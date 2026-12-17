
import os
import time
import uuid
import logging
import asyncio
import secrets

from contextlib import asynccontextmanager

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Security,
)

from fastapi.security import APIKeyHeader

from fastapi.concurrency import (
    run_in_threadpool,
)

from fastapi.responses import JSONResponse

from api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestResponse,
)

from api.ingestion_service import (
    run_ingestion_service,
)

from retrieval.vector_store import (
    get_qdrant_client,
    get_collection_count,
    DEVELOPMENT_COLLECTION,
    VERIFIED_COLLECTION,
)

from generation.rag_pipeline import (
    answer_question,
    external_inference_allowed,
)


load_dotenv()


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger(
    "curriculum_rag.api"
)


SERVICE_NAME = (
    "Multilingual Curriculum RAG Service"
)

SERVICE_VERSION = "1.0.0"


admin_key_header = APIKeyHeader(
    name="X-Admin-Key",
    auto_error=False,
    description="Administrator ingestion API key",
)


def ingestion_configured():

    return bool(
        os.getenv(
            "INGEST_ADMIN_KEY",
            "",
        ).strip()
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.chat_semaphore = (
        asyncio.Semaphore(1)
    )

    app.state.ingestion_running = False

    logger.info(
        "Service starting | version=%s",
        SERVICE_VERSION,
    )

    yield

    logger.info(
        "Service shutting down"
    )


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Tamil Nadu State Board Class 10 "
        "multilingual educational RAG API."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(
    request: Request,
    call_next,
):

    request_id = str(uuid.uuid4())

    started_at = time.perf_counter()

    try:

        response = await call_next(request)

    except Exception:

        logger.exception(
            "Unhandled request error | "
            "request_id=%s",
            request_id,
        )

        response = JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "request_id": request_id,
            },
        )

    latency = round(
        time.perf_counter() - started_at,
        4,
    )

    response.headers[
        "X-Request-ID"
    ] = request_id

    response.headers[
        "X-Process-Time"
    ] = str(latency)

    logger.info(
        "request_id=%s | method=%s | "
        "path=%s | status=%s | "
        "latency=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency,
    )

    return response


@app.get("/")
async def root():

    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "documentation": "/docs",
        "health": "/health",
        "chat": "/chat",
        "ingestion": "/ingest",
    }


def check_qdrant():

    client = get_qdrant_client()

    client.get_collections()

    return {
        "development_vectors": (
            get_collection_count(
                DEVELOPMENT_COLLECTION
            )
        ),
        "verified_vectors": (
            get_collection_count(
                VERIFIED_COLLECTION
            )
        ),
    }


@app.get(
    "/health",
    response_model=HealthResponse,
)
async def health(request: Request):

    try:

        counts = await run_in_threadpool(
            check_qdrant
        )

        return HealthResponse(
            status="healthy",
            service=SERVICE_NAME,
            version=SERVICE_VERSION,
            qdrant_connected=True,
            development_vectors=counts[
                "development_vectors"
            ],
            verified_vectors=counts[
                "verified_vectors"
            ],
            external_inference_enabled=(
                external_inference_allowed()
            ),
            generation_configured=bool(
                os.getenv(
                    "GROQ_API_KEY",
                    "",
                ).strip()
            ),
            ingestion_configured=(
                ingestion_configured()
            ),
            ingestion_running=(
                request.app.state.ingestion_running
            ),
        )

    except Exception as exc:

        logger.error(
            "Health check failed | error=%s",
            type(exc).__name__,
        )

        result = HealthResponse(
            status="degraded",
            service=SERVICE_NAME,
            version=SERVICE_VERSION,
            qdrant_connected=False,
            external_inference_enabled=(
                external_inference_allowed()
            ),
            generation_configured=bool(
                os.getenv(
                    "GROQ_API_KEY",
                    "",
                ).strip()
            ),
            ingestion_configured=(
                ingestion_configured()
            ),
            ingestion_running=(
                request.app.state.ingestion_running
            ),
        )

        return JSONResponse(
            status_code=503,
            content=result.model_dump(),
        )


@app.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(
    payload: ChatRequest,
    request: Request,
):

    if request.app.state.ingestion_running:

        raise HTTPException(
            status_code=503,
            detail=(
                "Dataset ingestion is running. "
                "Please try again later."
            ),
        )

    try:

        await asyncio.wait_for(
            request.app.state.chat_semaphore.acquire(),
            timeout=10,
        )

    except asyncio.TimeoutError:

        raise HTTPException(
            status_code=503,
            detail=(
                "Service is busy. "
                "Please try again shortly."
            ),
        )

    try:

        result = await run_in_threadpool(
            answer_question,
            query=payload.query,
            subject=payload.subject,
            medium=payload.medium,
            chapter=payload.chapter,
            response_language=(
                payload.response_language
            ),
        )

        validated = ChatResponse(**result)

        if validated.status == "error":

            return JSONResponse(
                status_code=503,
                content=validated.model_dump(),
            )

        return validated

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception as exc:

        logger.error(
            "Chat processing failed | error=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The retrieval or generation "
                "service is unavailable."
            ),
        )

    finally:

        request.app.state.chat_semaphore.release()


@app.post(
    "/ingest",
    response_model=IngestResponse,
    tags=["Ingestion"],
    summary="Rebuild curriculum vector indexes",
)
async def ingest(
    request: Request,
    admin_key: str | None = Security(
        admin_key_header
    ),
):

    expected_key = os.getenv(
        "INGEST_ADMIN_KEY",
        "",
    ).strip()

    if not expected_key:

        raise HTTPException(
            status_code=503,
            detail=(
                "Ingestion administration "
                "is not configured."
            ),
        )

    if (
        not admin_key
        or not secrets.compare_digest(
            admin_key.encode("utf-8"),
            expected_key.encode("utf-8"),
        )
    ):

        raise HTTPException(
            status_code=403,
            detail="Invalid administrator key",
        )

    semaphore = (
        request.app.state.chat_semaphore
    )

    if (
        request.app.state.ingestion_running
        or semaphore.locked()
    ):

        raise HTTPException(
            status_code=409,
            detail=(
                "Another chat or ingestion "
                "operation is running."
            ),
        )

    await semaphore.acquire()

    request.app.state.ingestion_running = True

    logger.info(
        "Authorized ingestion started"
    )

    try:

        result = await run_in_threadpool(
            run_ingestion_service
        )

        return IngestResponse(**result)

    except ValueError as exc:

        logger.warning(
            "Ingestion validation failed | error=%s",
            str(exc),
        )

        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

    except Exception as exc:

        logger.exception(
            "Ingestion failed | error=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Ingestion failed. "
                "Check server logs."
            ),
        )

    finally:

        request.app.state.ingestion_running = False

        semaphore.release()
