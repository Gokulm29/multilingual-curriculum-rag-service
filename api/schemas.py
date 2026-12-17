
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
)


Subject = Literal[
    "english",
    "tamil",
    "mathematics",
]

Medium = Literal[
    "english",
    "tamil",
]

ResponseLanguage = Literal[
    "auto",
    "english",
    "tamil",
    "tanglish",
]


class ChatRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="Student question",
    )

    subject: Subject | None = None

    medium: Medium | None = None

    chapter: str | None = Field(
        default=None,
        max_length=200,
    )

    response_language: ResponseLanguage = (
        "auto"
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Question cannot be empty"
            )

        return value


class Citation(BaseModel):

    citation_id: str

    parent_id: str

    source: str | None = None

    subject: str | None = None

    medium: str | None = None

    chapter: str | None = None

    section: str | None = None

    printed_page: int | None = None

    pdf_page: int | None = None

    accuracy_verified: bool = False


class TokenUsage(BaseModel):

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0


class LatencyMetrics(BaseModel):

    retrieval_seconds: float = 0.0

    generation_seconds: float = 0.0

    total_seconds: float = 0.0


class ChatResponse(BaseModel):

    status: Literal[
        "answered",
        "refused",
        "blocked",
        "error",
    ]

    question: str

    answer: str

    reason: str

    response_language: str

    citations: list[Citation] = Field(
        default_factory=list
    )

    model: str | None = None

    usage: TokenUsage

    latency: LatencyMetrics


class HealthResponse(BaseModel):

    status: Literal[
        "healthy",
        "degraded",
    ]

    service: str

    version: str

    qdrant_connected: bool

    development_vectors: int = 0

    verified_vectors: int = 0

    external_inference_enabled: bool

    generation_configured: bool

    ingestion_configured: bool = False

    ingestion_running: bool = False


class IngestResponse(BaseModel):

    status: Literal["success"]

    ingestion_id: str

    total_pages: int = Field(ge=0)

    verified_pages: int = Field(ge=0)

    development_vectors: int = Field(ge=0)

    verified_vectors: int = Field(ge=0)

    development_collection: str

    verified_collection: str

    processing_time_seconds: float = Field(ge=0)
