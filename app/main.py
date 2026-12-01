from contextlib import asynccontextmanager
import json
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import Response

from app.api.routes import router
from app.config import (
    AGENT_SESSION_DB,
    APP_ENV,
    APP_PORT,
    APP_TITLE,
    APP_VERSION,
    COLL_DOCUMENT_CHUNKS,
    COLL_GRIS,
    COLL_RULINGS,
    DEFAULT_ENGINE_MODE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    ONNX_BGE_M3_REPO,
    VECTOR_DB_BASE_URL,
)
from app.core.trace import log_trace, request_id_var
from app.services.embedder import get_bge_m3_embedder


def _warmup_embedding_model() -> None:
    try:
        info = get_bge_m3_embedder().warmup()
        log_trace("WARMUP_OK", "AI-API", "Background BGE-M3 warmup complete", data=info)
    except Exception as exc:
        log_trace("WARMUP_ERR", "AI-API", f"Background embedding warmup failed: {exc}", level="WARN")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log_trace(
        "STARTUP",
        "AI-API BOOT",
        "Hierarchical Customs RAG v0.80 + Agent V1.7 configuration loaded",
        data={
            "app_title": APP_TITLE,
            "version": APP_VERSION,
            "env": APP_ENV,
            "port": APP_PORT,
            "vector_db_base_url": VECTOR_DB_BASE_URL,
            "collections": [COLL_DOCUMENT_CHUNKS, COLL_GRIS, COLL_RULINGS],
            "default_top_k": DEFAULT_TOP_K,
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "onnx_repo": ONNX_BGE_M3_REPO,
            "gemini_model": GEMINI_MODEL,
            "gemini_fallback_model": GEMINI_FALLBACK_MODEL,
            "gemini_api_key": GEMINI_API_KEY or "",
            "default_engine_mode": DEFAULT_ENGINE_MODE,
            "agent_session_db": AGENT_SESSION_DB,
        },
    )
    threading.Thread(target=_warmup_embedding_model, daemon=True, name="embed-warmup").start()
    yield
    log_trace("SHUTDOWN", "AI-API EXIT", "AI RAG service shutting down")


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="RAG API for answering user questions using a vector database.",
    lifespan=lifespan,
)


@app.middleware("http")
async def trace_http_requests(request: Request, call_next):
    req_id = request.headers.get("x-request-id") or f"ai-{uuid.uuid4().hex[:8]}"
    token = request_id_var.set(req_id)
    start = time.perf_counter()

    body_bytes = await request.body()
    parsed_req_body = None
    if body_bytes:
        try:
            parsed_req_body = json.loads(body_bytes.decode("utf-8"))
        except Exception:
            parsed_req_body = body_bytes.decode("utf-8", errors="replace")

    async def receive():
        return {"type": "http.request", "body": body_bytes, "more_body": False}

    request._receive = receive  # Preserve body for FastAPI endpoint handlers.
    is_health = request.url.path in ("/", "/api/v1/health")
    if not is_health:
        log_trace(
            "REQ_IN",
            "BACKEND -> AI-API",
            f"{request.method} {request.url.path} (client={request.client.host if request.client else 'unknown'})",
            data=parsed_req_body,
        )

    try:
        response = await call_next(request)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        log_trace(
            "ERR_OUT",
            "AI-API -> BACKEND",
            f"{request.method} {request.url.path} raised {type(exc).__name__} after {elapsed_ms:.1f}ms: {exc}",
            level="ERROR",
        )
        request_id_var.reset(token)
        raise

    resp_chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        resp_chunks.append(chunk)
    resp_body = b"".join(resp_chunks)

    parsed_resp_body = None
    if resp_body:
        try:
            parsed_resp_body = json.loads(resp_body.decode("utf-8"))
        except Exception:
            parsed_resp_body = resp_body.decode("utf-8", errors="replace")

    elapsed_ms = (time.perf_counter() - start) * 1000
    if not is_health or response.status_code >= 400:
        log_trace(
            "RES_OUT",
            "AI-API -> BACKEND",
            f"HTTP {response.status_code} for {request.method} {request.url.path} in {elapsed_ms:.1f}ms",
            data=parsed_resp_body,
            level="ERROR" if response.status_code >= 400 else "INFO",
        )

    rebuilt_headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
    rebuilt_headers["X-Request-Id"] = req_id
    request_id_var.reset(token)
    return Response(
        content=resp_body,
        status_code=response.status_code,
        headers=rebuilt_headers,
        media_type=response.media_type,
    )


app.include_router(router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": f"{APP_TITLE} is running",
        "version": APP_VERSION,
        "environment": APP_ENV,
    }
