from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.config import APP_TITLE, DEFAULT_ENGINE_MODE, EMBEDDING_MODEL_NAME, VECTOR_DB_BASE_URL
from app.core.errors import VectorDBConnectionError
from app.core.trace import log_trace
from app.schemas import QueryRequest, QueryResponse
from app.services.agent_service import CustomsAgentService
from app.services.answer_generator import AnswerGenerator
from app.services.embedder import get_bge_m3_embedder
from app.services.rag_service import RAGService
from app.services.vector_db_client import VectorDBClient

router = APIRouter(prefix="/api/v1", tags=["rag"])


@lru_cache(maxsize=1)
def get_vector_db_client() -> VectorDBClient:
    return VectorDBClient()


@lru_cache(maxsize=1)
def get_answer_generator() -> AnswerGenerator:
    return AnswerGenerator()


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService(
        vector_db_client=get_vector_db_client(),
        answer_generator=get_answer_generator(),
    )


@lru_cache(maxsize=1)
def get_agent_service() -> CustomsAgentService:
    return CustomsAgentService(
        vector_db_client=get_vector_db_client(),
        answer_generator=get_answer_generator(),
    )


@router.get("/health")
def health() -> dict[str, Any]:
    embedder = get_bge_m3_embedder()
    db_client = get_vector_db_client()
    return {
        "status": "ok",
        "service": APP_TITLE,
        "vector_db_url": VECTOR_DB_BASE_URL,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_backend": embedder.backend_name or "pending_warmup",
        "embedder_ready": embedder.is_ready,
        "default_mode": DEFAULT_ENGINE_MODE,
        "collections": db_client.get_collection_stats(),
    }


@router.post("/query", response_model=QueryResponse)
def ask_question(
    payload: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
    agent_service: CustomsAgentService = Depends(get_agent_service),
) -> QueryResponse:
    mode = payload.mode or DEFAULT_ENGINE_MODE
    try:
        if mode == "rag":
            return rag_service.answer_query(
                query=payload.query,
                top_k=payload.top_k,
                filters=payload.filters,
                conversation_id=payload.conversation_id,
            )
        return agent_service.handle_turn(
            query=payload.query,
            conversation_id=payload.conversation_id,
            file_paths=payload.file_paths,
        )
    except VectorDBConnectionError as exc:
        log_trace("ROUTE_ERR", "AI-API", f"VectorDBConnectionError: {exc}", level="ERROR")
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/sessions/{conversation_id}")
def get_session(
    conversation_id: str,
    agent_service: CustomsAgentService = Depends(get_agent_service),
) -> dict[str, Any]:
    return agent_service.get_session(conversation_id)


@router.delete("/sessions/{conversation_id}")
def delete_session(
    conversation_id: str,
    agent_service: CustomsAgentService = Depends(get_agent_service),
) -> dict[str, Any]:
    return agent_service.clear_session(conversation_id)
