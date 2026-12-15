"""Run: python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000."""
import hmac
import json
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from backend.datasets import MAX_BYTES, clean_dataset
from backend.learning import LESSONS
from backend.schemas import CheckRequest, CheckResponse, CompareItem, CompareRequest, CompareResponse
from backend.service import check_document

logger = logging.getLogger(__name__)


def authorize(x_api_key: Annotated[str | None, Header()] = None):
    expected = os.environ.get("GRAMMARCHECK_API_KEY", "")
    if expected and not hmac.compare_digest(expected, x_api_key or ""):
        raise HTTPException(401, "API key không hợp lệ.")


app = FastAPI(title="GrammarCheck · Tiếng Việt", version="1.1.0",
              description="API dùng chung cho studio web, tài liệu, học tiếng Việt và dữ liệu NLP.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[item.strip() for item in os.environ.get("GRAMMARCHECK_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")],
    allow_origin_regex=r"chrome-extension://[a-p]{32}",
    allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def studio_home():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"status": "ok", "docs": "/docs"}


@app.exception_handler(ValueError)
async def invalid_input(request, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def missing_model(request, exc):
    return JSONResponse(status_code=503, content={"detail": "Chưa có checkpoint. Hãy huấn luyện mô hình được chọn."})


@app.exception_handler(Exception)
async def inference_error(request, exc):
    # Avoid putting user text into logs or responses.
    logger.error("Request failed (%s)", type(exc).__name__)
    return JSONResponse(status_code=503, content={"detail": "Chưa xử lý được yêu cầu. Kiểm tra mô hình và cấu hình máy chủ."})


@app.get("/health", dependencies=[Depends(authorize)])
def health():
    return {"status": "ok", "version": "1.1.0"}


@app.get("/v1/lessons", dependencies=[Depends(authorize)])
def lessons():
    return {"lessons": LESSONS}


@app.post("/v1/check", response_model=CheckResponse, dependencies=[Depends(authorize)])
def check(request: CheckRequest):
    return check_document(request)


@app.post("/v1/compare", response_model=CompareResponse, dependencies=[Depends(authorize)])
def compare(request: CompareRequest):
    labels = {
        "ml": "ML Baseline (CPU)",
        "bilstm": "BiLSTM + Attention",
        "transformer": "ViT5 Transformer",
        "hybrid": "Hybrid (ViT5 + Luật ML)",
    }
    items = []
    for name, label in labels.items():
        res = check_document(CheckRequest(
            text=request.text, model=name, mode="document",
            preserve_style=request.preserve_style, normalize_abbrev=request.normalize_abbrev,
            protected_terms=request.protected_terms,
        ))
        items.append(CompareItem(model=name, label=label, output=res.output,
                                 edits=res.edits, seconds=res.seconds))
    return CompareResponse(input=request.text, results=items)


@app.post("/v1/datasets/clean", dependencies=[Depends(authorize)])
async def dataset(
    file: Annotated[UploadFile, File()],
    column: Annotated[str, Form(max_length=100)] = "text",
    model: Annotated[str, Form()] = "ml",
    preserve_style: Annotated[bool, Form()] = True,
    normalize_abbrev: Annotated[bool, Form()] = False,
    protected_terms: Annotated[str, Form()] = "[]",
):
    try:
        data = await file.read(MAX_BYTES + 1)
    finally:
        await file.close()
    try:
        terms = json.loads(protected_terms)
        validated = CheckRequest(text="validate", model=model, protected_terms=terms,
                                 preserve_style=preserve_style, normalize_abbrev=normalize_abbrev)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Cấu hình mô hình hoặc thuật ngữ không hợp lệ.") from exc
    options = validated.model_dump(exclude={"text", "mode"})
    return await run_in_threadpool(clean_dataset, data, file.filename or "", column, options)
