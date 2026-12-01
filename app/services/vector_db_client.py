from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

import chromadb

from app.config import (
    COLL_DOCUMENT_CHUNKS,
    COLL_GRIS,
    COLL_RULINGS,
    DEFAULT_COLLECTION,
    TOP_K_GRIS,
    TOP_K_RULINGS,
    TOP_K_TABLES,
    TOP_K_TEXT,
    VECTOR_DB_BASE_URL,
)
from app.core.errors import VectorDBConnectionError
from app.core.trace import log_trace
from app.services.embedder import BgeM3Embedder, get_bge_m3_embedder


class VectorDBClient:
    """3-collection Hierarchical ChromaDB client using BGE-M3 (1024-dim) embeddings."""

    def __init__(
        self,
        base_url: str = VECTOR_DB_BASE_URL,
        default_collection: str = DEFAULT_COLLECTION,
        embedder: BgeM3Embedder | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_collection = default_collection
        self.coll_document_chunks = COLL_DOCUMENT_CHUNKS
        self.coll_gris = COLL_GRIS
        self.coll_rulings = COLL_RULINGS
        self.embedder = embedder or get_bge_m3_embedder()
        self._chroma_client = self._create_chroma_client()

    def _create_chroma_client(self) -> Any | None:
        try:
            parsed = urlparse(self.base_url)
            return chromadb.HttpClient(
                host=parsed.hostname or "127.0.0.1",
                port=parsed.port or (443 if parsed.scheme == "https" else 8000),
                ssl=parsed.scheme == "https",
                tenant="default_tenant",
                database="default_database",
            )
        except Exception:
            return None

    def get_collection_stats(self) -> dict[str, int]:
        if self._chroma_client is None:
            return {}
        stats: dict[str, int] = {}
        for name in (self.coll_document_chunks, self.coll_gris, self.coll_rulings):
            try:
                stats[name] = self._chroma_client.get_collection(name).count()
            except Exception:
                stats[name] = -1
        return stats

    def _query_collection(
        self,
        collection_name: str,
        query_text: str,
        top_k: int,
        where: dict[str, Any] | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        if self._chroma_client is None:
            raise VectorDBConnectionError("ChromaDB HTTP client is unavailable.")
        if top_k <= 0:
            return []

        emb = query_embedding if query_embedding is not None else self.embedder.embed_query(query_text)
        t0 = time.perf_counter()
        log_trace(
            "DB_REQ",
            "AI-API -> CHROMADB",
            f"Querying {self.base_url} collection='{collection_name}' n_results={top_k}",
            data={"embedding_dim": len(emb), "where": where},
        )
        try:
            handle = self._chroma_client.get_collection(collection_name)
            total = handle.count()
            if total == 0:
                return []
            kwargs: dict[str, Any] = {
                "query_embeddings": [emb],
                "n_results": min(top_k, total, 20),
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                kwargs["where"] = where
            raw = handle.query(**kwargs)
        except Exception as exc:
            log_trace(
                "DB_ERR",
                "CHROMADB -> AI-API",
                f"Query failed on '{collection_name}': {exc}",
                level="ERROR",
            )
            raise VectorDBConnectionError(
                f"Unable to query Chroma collection '{collection_name}': {exc}"
            ) from exc

        normalized = self._normalize_chroma_response(raw)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log_trace(
            "DB_RES",
            "CHROMADB -> AI-API",
            f"Collection '{collection_name}' returned {len(normalized)} docs in {elapsed_ms:.1f}ms",
            data={
                "ids": [item.get("id") for item in normalized],
                "distances": [item.get("cosine_distance") for item in normalized],
            },
        )
        return normalized

    def _normalize_chroma_response(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        distances = data.get("distances") or []
        ids = data.get("ids") or []

        normalized: list[dict[str, Any]] = []
        for batch_index, batch_documents in enumerate(documents):
            batch_metadata = metadatas[batch_index] if batch_index < len(metadatas) else []
            batch_distances = distances[batch_index] if batch_index < len(distances) else []
            batch_ids = ids[batch_index] if batch_index < len(ids) else []

            for item_index, content in enumerate(batch_documents):
                metadata = (batch_metadata[item_index] if item_index < len(batch_metadata) else {}) or {}
                doc_id = batch_ids[item_index] if item_index < len(batch_ids) else None
                distance = batch_distances[item_index] if item_index < len(batch_distances) else None
                dist_val = round(float(distance), 4) if distance is not None else None
                score_val = max(0.0, round(1.0 - float(distance), 4)) if distance is not None else None
                normalized.append(
                    {
                        "id": doc_id,
                        "content": content or "",
                        "cosine_distance": dist_val,
                        "score": score_val,
                        "metadata": metadata,
                    }
                )
        return normalized

    def retrieve_tariff_tables(
        self,
        query: str,
        top_k: int = TOP_K_TABLES,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        return self._query_collection(
            self.coll_document_chunks,
            query,
            top_k=top_k,
            where={"type": "table"},
            query_embedding=query_embedding,
        )

    def retrieve_chapter_text(
        self,
        query: str,
        top_k: int = TOP_K_TEXT,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        return self._query_collection(
            self.coll_document_chunks,
            query,
            top_k=top_k,
            where={"type": "text"},
            query_embedding=query_embedding,
        )

    def get_gri_guidance(
        self,
        query: str,
        top_k: int = TOP_K_GRIS,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._query_collection(
            self.coll_gris,
            query,
            top_k=top_k,
            where=None,
            query_embedding=query_embedding,
        )
        return [
            {
                "id": item["id"],
                "rule": item["metadata"].get("rule", "GRI"),
                "text": item["content"],
                "content": item["content"],
                "cosine_distance": item["cosine_distance"],
                "score": item["score"],
                "metadata": item["metadata"],
            }
            for item in rows
        ]

    def get_precedent_rulings(
        self,
        query: str,
        top_k: int = TOP_K_RULINGS,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._query_collection(
            self.coll_rulings,
            query,
            top_k=top_k,
            where=None,
            query_embedding=query_embedding,
        )
        return [
            {
                "id": item["id"],
                "order_number": item["metadata"].get("order_number", "CAAR"),
                "source_file": item["metadata"].get("source_file", ""),
                "heading_code": item["metadata"].get("heading_code", ""),
                "legal_text": item["content"],
                "content": item["content"],
                "cosine_distance": item["cosine_distance"],
                "score": item["score"],
                "metadata": item["metadata"],
            }
            for item in rows
        ]

    def retrieve_hierarchical_bundle(
        self,
        query: str,
        top_tables: int = TOP_K_TABLES,
        top_text: int = TOP_K_TEXT,
        top_gris: int = TOP_K_GRIS,
        top_rulings: int = TOP_K_RULINGS,
    ) -> dict[str, list[dict[str, Any]]]:
        """Execute RAG v0.80 sequential 4-step retrieval using one shared BGE-M3 embedding."""
        query_embedding = self.embedder.embed_query(query)
        tariff_tables = self.retrieve_tariff_tables(query, top_k=top_tables, query_embedding=query_embedding)
        chapter_text = self.retrieve_chapter_text(query, top_k=top_text, query_embedding=query_embedding)
        gri_guidance = self.get_gri_guidance(query, top_k=top_gris, query_embedding=query_embedding)
        precedents = self.get_precedent_rulings(query, top_k=top_rulings, query_embedding=query_embedding)
        return {
            "tariff_tables": tariff_tables,
            "chapter_text": chapter_text,
            "gri_guidance": gri_guidance,
            "precedents": precedents,
        }

    def search(
        self,
        query: str,
        collection: str | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        target = collection or self.default_collection
        return self._query_collection(target, query, top_k=top_k, where=filters)
