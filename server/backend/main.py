"""
Complaint Routing System — FastAPI backend.

Layering rule from CLAUDE.md: this file contains NO model or NLP logic. It
validates requests, calls `nlp.prediction.service` (which owns all model
work) and `database.db` (which owns all persistence), and shapes responses.

Run locally:
    uvicorn server.backend.main:app --reload
Then open http://127.0.0.1:8000       (frontend UI)
     http://127.0.0.1:8000/docs       (interactive API docs)
"""

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server.backend.schemas.complaint import (
    ROUTING_STATUSES,
    ComplaintListResponse,
    ComplaintRequest,
    HealthResponse,
    PredictionResponse,
    QueueSummaryResponse,
    StatusUpdateRequest,
    StatusUpdateResponse,
)
from server.database import db
from server.nlp.labels import taxonomy

FRONTEND_DIR = "client"

# SQLite's INTEGER column is a signed 64-bit int. Without this upper bound, a
# path parameter typed only as `int` accepts Python's arbitrary-precision
# integers, and something like GET /complaints/99999999999999999999999999
# reaches sqlite3's parameter binding, which raises
# `OverflowError: Python int too large to convert to SQLite INTEGER` -
# unhandled, so it surfaces to the client as a raw 500 instead of a clean
# 4xx. Found by testing, confirmed against a running server, reproducible on
# both endpoints below before this fix.
SQLITE_MAX_INTEGER = 2**63 - 1

# Populated at startup. Kept module-level so the model is loaded exactly
# once per process rather than per request.
routing_service = None
model_load_error = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the database table and load the trained model once, at startup."""
    global routing_service, model_load_error

    db.init_db()

    try:
        from server.nlp.prediction.service import ComplaintRoutingService

        routing_service = ComplaintRoutingService()
        print(f"Model loaded: {routing_service.model_info()}")
    except Exception as exc:  # noqa: BLE001 - surfaced via /health and 503s
        model_load_error = str(exc)
        print(f"WARNING: model could not be loaded — prediction endpoints will return 503. ({exc})")

    yield

    # Explicit shutdown: close the MongoDB client rather than leaving it for
    # garbage collection. One client is shared for the whole process
    # (database/db.py), so there is exactly one place that needs closing.
    db.close_client()


app = FastAPI(
    title="Complaint Routing System",
    description="Classifies a customer complaint into a department and urgency level, then routes it.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local demo app; tighten before any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_model():
    if routing_service is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No trained model is loaded. Train one first: "
                "`python -m server.nlp.training.prepare_data` then "
                "`python -m server.nlp.training.train --model_type gru --multi_task`. "
                f"Loader error: {model_load_error}"
            ),
        )
    return routing_service


@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness check plus which model is serving and how many complaints are stored."""
    return HealthResponse(
        status="ok",
        model_loaded=routing_service is not None,
        model_info=routing_service.model_info() if routing_service else None,
        departments=taxonomy.DEPARTMENTS,
        urgency_levels=taxonomy.URGENCY_LEVELS,
        database_complaints=db.count_complaints(),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ComplaintRequest):
    """Classify and route a complaint WITHOUT saving it."""
    service = _require_model()
    result = service.predict(request.complaint)

    if result.get("status") == "error":
        raise HTTPException(status_code=422, detail=result.get("error", "Could not process this complaint."))

    return result


@app.post("/complaints", response_model=PredictionResponse, status_code=201)
def create_complaint(request: ComplaintRequest):
    """Classify a complaint AND save it (plus its routing decision) to the database."""
    service = _require_model()
    result = service.predict(request.complaint)

    if result.get("status") == "error":
        raise HTTPException(status_code=422, detail=result.get("error", "Could not process this complaint."))

    complaint_id = db.save_complaint(result, routing_status=result["routing_status"])
    result["complaint_id"] = complaint_id
    return result


@app.get("/complaints", response_model=ComplaintListResponse)
def list_complaints(
    limit: int = Query(50, ge=1, le=200, description="How many complaints to return."),
    offset: int = Query(0, ge=0, description="How many complaints to skip (for paging)."),
    status: Optional[str] = Query(None, description="Filter by routing status, e.g. needs_review."),
    department: Optional[str] = Query(None, description="Filter by department name."),
    urgency: Optional[str] = Query(None, description="Filter by urgency: Low, Medium or High."),
    search: Optional[str] = Query(None, min_length=1, max_length=200,
                                  description="Free-text search within the complaint."),
    sort: str = Query("recent", description="recent (newest first), priority (most urgent first), or oldest."),
):
    """
    Complaint history with optional filtering and search.

    `sort=priority` is what the review queue uses: High urgency first, and
    oldest-first within each urgency level so nothing starves.
    """
    if status is not None and status not in ROUTING_STATUSES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown status {status!r}. Must be one of: {', '.join(ROUTING_STATUSES)}.",
        )
    if sort not in db.SORT_ORDERS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown sort {sort!r}. Must be one of: {', '.join(db.SORT_ORDERS)}.",
        )

    filters = dict(status=status, department=department, urgency=urgency, search=search)
    complaints = db.list_complaints(limit=limit, offset=offset, sort=sort, **filters)
    return ComplaintListResponse(
        total=db.count_complaints(**filters),
        count=len(complaints),
        complaints=complaints,
    )


@app.get("/queue/summary", response_model=QueueSummaryResponse)
def queue_summary():
    """Counts per routing status and per urgency - drives the queue dashboard."""
    return db.queue_summary()


@app.patch("/complaints/{complaint_id}/status", response_model=StatusUpdateResponse)
def update_status(
    request: StatusUpdateRequest,
    complaint_id: int = Path(..., gt=0, le=SQLITE_MAX_INTEGER),
):
    """
    Move a complaint through the queue, e.g. needs_review -> in_progress ->
    resolved. This is how a reviewer works through flagged complaints.
    """
    if db.get_complaint(complaint_id) is None:
        raise HTTPException(status_code=404, detail=f"No complaint found with id {complaint_id}.")

    updated = db.update_routing_status(complaint_id, request.routing_status)
    return StatusUpdateResponse(
        id=complaint_id, routing_status=request.routing_status, updated=updated
    )


@app.get("/complaints/{complaint_id}", response_model=dict)
def get_complaint(complaint_id: int = Path(..., gt=0, le=SQLITE_MAX_INTEGER)):
    """One saved complaint with its full routing decision."""
    record = db.get_complaint(complaint_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No complaint found with id {complaint_id}.")
    return record


# ---------------------------------------------------------------------------
# Frontend (served by the same process so the demo needs only one command).
# Mounted last so it never shadows an API route above.
# ---------------------------------------------------------------------------
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
