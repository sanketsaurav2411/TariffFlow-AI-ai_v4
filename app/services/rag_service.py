from __future__ import annotations

import re
import time
from typing import Any

from app.config import TOP_K_GRIS, TOP_K_RULINGS, TOP_K_TABLES, TOP_K_TEXT
from app.core.trace import log_trace
from app.schemas import QueryResponse
from app.services.answer_generator import AnswerGenerator
from app.services.vector_db_client import VectorDBClient


def extract_hs_summary_from_markdown(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of headline HS code and duty rate from an adjudication report."""
    if not text:
        return None
    code_match = re.search(
        r"(?:Determined\s+8-Digit\s+(?:ITC-)?HS\s+Code|ITC-HS\s+Classification)\s*:?\*{0,2}\s*`?(\d{4}[\s.]?\d{2}[\s.]?\d{2})`?",
        text,
        re.IGNORECASE,
    )
    if not code_match:
        return None
    digits_only = re.sub(r"\D", "", code_match.group(1))
    if len(digits_only) != 8:
        return None
    rate_match = re.search(r"Standard\s+Rate(?:\s+of\s+Duty)?\s*:?\*{0,2}\s*([0-9]+(?:\.[0-9]+)?%)", text, re.IGNORECASE)
    gri_match = re.search(r"Primary\s+GRI\s*:?\*{0,2}\s*([^\n]+)", text, re.IGNORECASE)
    return {
        "final_itc_hs_code": f"{digits_only[:4]} {digits_only[4:6]} {digits_only[6:]}",
        "heading_4_digit": digits_only[:4],
        "subheading_6_digit": digits_only[:6],
        "duty_rate": rate_match.group(1).strip() if rate_match else None,
        "gri_applied": [gri_match.group(1).strip()] if gri_match else [],
    }


def summarize_bundle_for_trace(bundle: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "tariff_tables": [
            {
                "id": t.get("id"),
                "section": t["metadata"].get("section"),
                "chapter": t["metadata"].get("chapter"),
                "heading": t["metadata"].get("heading"),
                "distance": t.get("cosine_distance"),
                "preview": (t.get("content") or "")[:180],
            }
            for t in bundle.get("tariff_tables", [])
        ],
        "chapter_text": [
            {
                "id": t.get("id"),
                "section": t["metadata"].get("section"),
                "chapter": t["metadata"].get("chapter"),
                "distance": t.get("cosine_distance"),
                "preview": (t.get("content") or "")[:180],
            }
            for t in bundle.get("chapter_text", [])
        ],
        "gri_guidance": [
            {"rule": g.get("rule"), "distance": g.get("cosine_distance")}
            for g in bundle.get("gri_guidance", [])
        ],
        "precedents": [
            {
                "order_number": p.get("order_number"),
                "heading_code": p.get("heading_code"),
                "distance": p.get("cosine_distance"),
            }
            for p in bundle.get("precedents", [])
        ],
    }


class RAGService:
    """Hierarchical Customs RAG v0.80 pipeline (3 collections + BGE-M3 + Gemini adjudication)."""

    def __init__(
        self,
        vector_db_client: VectorDBClient | None = None,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        self.vector_db_client = vector_db_client or VectorDBClient()
        self.answer_generator = answer_generator or AnswerGenerator()

    def answer_query(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        conversation_id: str | None = None,
    ) -> QueryResponse:
        rag_start = time.perf_counter()
        log_trace(
            "RAG_STEP1",
            "AI-API -> RAG_v0.80",
            f"Running 4-step hierarchical retrieval over chroma_db_m3_8_v0.80",
            data={"query": query, "top_k": top_k, "filters": filters},
        )

        bundle = self.vector_db_client.retrieve_hierarchical_bundle(
            query=query,
            top_tables=TOP_K_TABLES,
            top_text=TOP_K_TEXT,
            top_gris=TOP_K_GRIS,
            top_rulings=TOP_K_RULINGS,
        )

        trace_summary = summarize_bundle_for_trace(bundle)
        log_trace(
            "RAG_STEP2",
            "CHROMADB -> RAG_v0.80",
            (
                f"Retrieved tables={len(bundle['tariff_tables'])}, text={len(bundle['chapter_text'])}, "
                f"gris={len(bundle['gri_guidance'])}, rulings={len(bundle['precedents'])}"
            ),
            data=trace_summary,
        )

        answer = self.answer_generator.adjudicate_hierarchical(query=query, bundle=bundle)
        cls_summary = extract_hs_summary_from_markdown(answer)
        total_ms = (time.perf_counter() - rag_start) * 1000
        evidence_summary = {
            "tables_count": len(bundle["tariff_tables"]),
            "text_count": len(bundle["chapter_text"]),
            "gris_count": len(bundle["gri_guidance"]),
            "rulings_count": len(bundle["precedents"]),
            "gris": [g.get("rule") for g in bundle["gri_guidance"]],
            "headings": [t["metadata"].get("heading") for t in bundle["tariff_tables"] if t["metadata"].get("heading")],
            "rulings": [p.get("order_number") for p in bundle["precedents"]],
        }

        log_trace(
            "RAG_DONE",
            "RAG_v0.80 -> AI-API",
            f"Completed RAG v0.80 adjudication in {total_ms:.1f}ms (answerChars={len(answer)})",
            data={"evidence_summary": evidence_summary, "classification": cls_summary},
        )
        return QueryResponse(
            answer=answer,
            query=query,
            mode="rag",
            conversation_id=conversation_id,
            classification=cls_summary,
            evidence_summary=evidence_summary,
        )
