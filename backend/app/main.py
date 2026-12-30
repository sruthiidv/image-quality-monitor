from __future__ import annotations

from contextlib import asynccontextmanager
import sqlite3

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.database import initialize, connect
from app.db import repository
from app.ml.quality_model import QualityModel
from app.ml.defect_model import DefectModel
from app.services.analysis_service import analyze
from app.services.image_validation import AnalysisError, validate_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.quality = None
    app.state.defect = None
    app.state.database_ready = False
    try:
        initialize(settings.database_path)
        app.state.database_ready = True
    except (OSError, sqlite3.Error):
        pass
    try:
        app.state.quality = QualityModel(settings.quality_artifact_path)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError):
        pass
    try:
        app.state.defect = DefectModel(settings.defect_artifact_path)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError):
        pass
    yield


app = FastAPI(title="Image Quality Monitor", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[get_settings().cors_origin], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(AnalysisError)
async def analysis_error_handler(_, exc: AnalysisError):
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_, __):
    return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "message": "The request fields are invalid."}})


@app.exception_handler(HTTPException)
async def http_error_handler(_, exc: HTTPException):
    code = "analysis_not_found" if exc.status_code == 404 else "invalid_request"
    return JSONResponse(status_code=exc.status_code, content={"error": {"code": code, "message": str(exc.detail)}})


def _ready() -> None:
    if not (app.state.database_ready and app.state.quality and app.state.defect):
        raise AnalysisError(503, "model_not_ready", "The required models or database are unavailable.")


@app.get("/api/v1/health")
def health():
    ready = bool(app.state.database_ready and app.state.quality and app.state.defect)
    body = {
        "status": "ok" if ready else "unavailable",
        "model_ready": app.state.quality is not None,
        "model_version": app.state.quality.version if app.state.quality else None,
        "defect_model_ready": app.state.defect is not None,
        "defect_model_version": app.state.defect.version if app.state.defect else None,
        "database_ready": app.state.database_ready,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.post("/api/v1/analyses", status_code=201)
async def create_analysis(file: UploadFile = File(...)):
    _ready()
    image, content_type, filename = await validate_image(file, app.state.settings)
    try:
        record = analyze(image, filename, content_type, app.state.quality, app.state.defect)
        repository.save(app.state.settings.database_path, record)
    except Exception as exc:
        raise AnalysisError(500, "analysis_failed", "The image could not be analyzed.") from exc
    return record


@app.get("/api/v1/analyses")
def list_analyses(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    _ready()
    return repository.list_recent(app.state.settings.database_path, limit, offset)


@app.get("/api/v1/analyses/{analysis_id}")
def get_analysis(analysis_id: str):
    _ready()
    result = repository.get(app.state.settings.database_path, analysis_id)
    if result is None:
        raise HTTPException(404, "Analysis not found.")
    return result
