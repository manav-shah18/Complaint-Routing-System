"""
Request/response schemas for the complaint routing API.

Pydantic models, so FastAPI validates input and documents the API
automatically at /docs. Response models are intentionally permissive about
nested structures (Dict/List) — the prediction service owns that shape and
duplicating it here in full would mean updating two places every time the
model output changes.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

# The normal, user-facing complaint-length limit. Deliberately smaller than
# nlp.validation.validator.PIPELINE_TRUNCATION_CEILING (50,000) - that one is
# a backstop for callers that bypass this API entirely, not a competing "real"
# limit; see its docstring for the full reasoning. This is the number that
# actually governs every request through the live product.
MAX_COMPLAINT_LENGTH = 20000


class ComplaintRequest(BaseModel):
    complaint: str = Field(
        ...,
        description="The raw complaint text, exactly as the customer typed it.",
        examples=["Wells Fargo keeps calling me about a debt I already paid."],
    )

    @field_validator("complaint")
    @classmethod
    def complaint_must_be_usable(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Complaint text cannot be empty or only whitespace.")
        if len(stripped) < 10:
            raise ValueError("Complaint text is too short to classify — please give at least 10 characters.")
        if len(stripped) > MAX_COMPLAINT_LENGTH:
            raise ValueError(f"Complaint text is too long (max {MAX_COMPLAINT_LENGTH} characters).")
        return stripped


class PredictionResponse(BaseModel):
    status: str
    complaint: str
    department: str
    department_confidence: Optional[float] = None
    suggested_department: Optional[str] = None
    suggested_department_confidence: Optional[float] = None
    department_probabilities: Dict[str, float]
    urgency: str
    urgency_confidence: Optional[float] = None
    urgency_probabilities: Optional[Dict[str, float]] = None
    urgency_source: str
    entities: List[Dict[str, Any]] = []
    order_ids: List[str] = []
    extracted_information: Dict[str, Any] = {}
    nlp_steps: Dict[str, Any] = {}
    explanation: Dict[str, Any] = {}
    model_info: Dict[str, Any] = {}
    routing_status: str
    review_reasons: List[str] = []
    input_quality: Dict[str, Any] = {}
    complaint_id: Optional[int] = None


class ComplaintRecord(BaseModel):
    id: int
    complaint_text: str
    department: str
    department_confidence: Optional[float] = None
    suggested_department: Optional[str] = None
    suggested_department_confidence: Optional[float] = None
    department_probabilities: Dict[str, float]
    urgency: str
    urgency_confidence: Optional[float] = None
    urgency_probabilities: Optional[Dict[str, float]] = None
    urgency_source: str
    entities: List[Dict[str, Any]] = []
    order_ids: List[str] = []
    extracted_information: Dict[str, Any] = {}
    explanation: Dict[str, Any] = {}
    review_reasons: Optional[List[str]] = None
    input_quality: Optional[Dict[str, Any]] = None
    routing_status: str
    model_run_name: Optional[str] = None
    created_at: str


class ComplaintListResponse(BaseModel):
    total: int
    count: int
    complaints: List[ComplaintRecord]


ROUTING_STATUSES = ("queued", "needs_review", "in_progress", "resolved", "rejected")


class StatusUpdateRequest(BaseModel):
    routing_status: str = Field(
        ...,
        description="New routing status.",
        examples=["resolved"],
    )

    @field_validator("routing_status")
    @classmethod
    def status_must_be_known(cls, value: str) -> str:
        if value not in ROUTING_STATUSES:
            raise ValueError(
                f"Unknown routing status {value!r}. Must be one of: {', '.join(ROUTING_STATUSES)}."
            )
        return value


class StatusUpdateResponse(BaseModel):
    id: int
    routing_status: str
    updated: bool


class QueueSummaryResponse(BaseModel):
    total: int
    by_status: Dict[str, int]
    by_urgency: Dict[str, int]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_info: Optional[Dict[str, Any]] = None
    departments: List[str]
    urgency_levels: List[str]
    database_complaints: int
