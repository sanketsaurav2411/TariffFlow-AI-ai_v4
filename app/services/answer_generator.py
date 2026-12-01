from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_FALLBACK_MODEL, GEMINI_MODEL
from app.core.trace import log_trace


def clean_json_keys(obj: Any) -> Any:
    """Recursively strips literal controls and escaped newline/tab sequences from dict keys."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            clean_key = re.sub(r"[\n\r\t]", "", str(k))
            clean_key = clean_key.replace("\\n", "").replace("\\r", "").replace("\\t", "").strip()
            cleaned[clean_key] = clean_json_keys(v)
        return cleaned
    if isinstance(obj, list):
        return [clean_json_keys(item) for item in obj]
    return obj


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    parsed = json.loads(text)
    if isinstance(parsed, dict):
        return clean_json_keys(parsed)
    return {"data": clean_json_keys(parsed)}


class AnswerGenerator:
    """Gemini answer synthesizer supporting RAG v0.80 adjudication, JSON schemas, vision/PDF, and tools."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        gemini_model: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key or GEMINI_API_KEY or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
        self.fallback_model = fallback_model or os.getenv("GEMINI_FALLBACK_MODEL", GEMINI_FALLBACK_MODEL)
        self._client = (
            genai.Client(
                api_key=self.gemini_api_key,
                http_options=types.HttpOptions(timeout=45_000),
            )
            if self.gemini_api_key
            else None
        )

    def _model_chain(self) -> list[str]:
        chain = [self.gemini_model]
        if self.fallback_model and self.fallback_model not in chain:
            chain.append(self.fallback_model)
        return chain

    def _log_response(self, stage: str, model_name: str, response: Any, elapsed_ms: float, preview: str) -> None:
        usage = getattr(response, "usage_metadata", None)
        usage_dict = None
        if usage is not None:
            usage_dict = {
                "prompt_token_count": getattr(usage, "prompt_token_count", None),
                "candidates_token_count": getattr(usage, "candidates_token_count", None),
                "total_token_count": getattr(usage, "total_token_count", None),
            }
        log_trace(
            stage,
            "GEMINI -> AI-API",
            f"Response from '{model_name}' in {elapsed_ms:.1f}ms (chars={len(preview)})",
            data={"usageMetadata": usage_dict, "preview": preview[:800]},
        )

    def _call_models(
        self,
        *,
        stage_label: str,
        contents: Any,
        system_instruction: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        response_mime_type: str | None = None,
        tools: list[types.Tool] | None = None,
    ) -> Any:
        if self._client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        last_exc: Exception | None = None
        chain = self._model_chain()
        for idx, model_name in enumerate(chain):
            t0 = time.perf_counter()
            log_trace(
                "LLM_REQ",
                "AI-API -> GEMINI",
                f"[{stage_label}] Calling '{model_name}' (temp={temperature}, max_tokens={max_output_tokens})",
                data={
                    "response_mime_type": response_mime_type,
                    "has_tools": bool(tools),
                    "system_chars": len(system_instruction or ""),
                },
            )
            try:
                cfg_kwargs: dict[str, Any] = {
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                }
                if system_instruction:
                    cfg_kwargs["system_instruction"] = system_instruction
                if response_mime_type:
                    cfg_kwargs["response_mime_type"] = response_mime_type
                if tools:
                    cfg_kwargs["tools"] = tools

                config = types.GenerateContentConfig(**cfg_kwargs)
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                preview = (getattr(response, "text", None) or "").strip()
                self._log_response("LLM_RES", model_name, response, elapsed_ms, preview)
                return response
            except Exception as exc:
                last_exc = exc
                log_trace(
                    "LLM_ERR",
                    "GEMINI -> AI-API",
                    f"[{stage_label}] Model '{model_name}' failed: {type(exc).__name__}: {exc}",
                    level="ERROR",
                )
                if idx + 1 < len(chain):
                    log_trace(
                        "LLM_RETRY",
                        "AI-API -> GEMINI",
                        f"Retrying [{stage_label}] with fallback model '{chain[idx + 1]}'",
                        level="WARN",
                    )
        raise RuntimeError(f"All Gemini models failed for {stage_label}: {last_exc}")

    def generate_text(
        self,
        system_instruction: str,
        user_prompt: str,
        *,
        stage_label: str = "TEXT_GEN",
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
    ) -> str:
        response = self._call_models(
            stage_label=stage_label,
            contents=user_prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        return (getattr(response, "text", None) or "").strip()

    def generate_json(
        self,
        system_instruction: str,
        user_prompt: str,
        *,
        stage_label: str = "JSON_GEN",
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> dict[str, Any]:
        # Reserve headroom for Gemini reasoning/thinking tokens so JSON isn't truncated.
        effective_tokens = max(max_output_tokens, 2048)
        response = self._call_models(
            stage_label=stage_label,
            contents=user_prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=effective_tokens,
            response_mime_type="application/json",
        )
        text = (getattr(response, "text", None) or "").strip()
        return parse_json_payload(text)

    def generate_multimodal_json(
        self,
        prompt_text: str,
        file_bytes: bytes,
        mime_type: str,
        *,
        stage_label: str = "DOC_VISION",
    ) -> dict[str, Any]:
        contents = [
            types.Part.from_text(text=prompt_text),
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
        ]
        response = self._call_models(
            stage_label=stage_label,
            contents=contents,
            temperature=0.0,
            max_output_tokens=2500,
            response_mime_type="application/json",
        )
        text = (getattr(response, "text", None) or "").strip()
        return parse_json_payload(text)

    def generate_with_tools(
        self,
        *,
        system_instruction: str,
        contents: list[Any],
        tools: list[types.Tool],
        stage_label: str = "TOOL_LOOP",
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
    ) -> Any:
        return self._call_models(
            stage_label=stage_label,
            contents=contents,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            tools=tools,
        )

    def format_hierarchical_context(self, bundle: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
        tariff_tables = bundle.get("tariff_tables") or []
        chapter_text = bundle.get("chapter_text") or []
        gri_guidance = bundle.get("gri_guidance") or []
        precedents = bundle.get("precedents") or []

        tariff_table_context = (
            "\n\n".join(
                [
                    f"[Tariff Table | {t['metadata'].get('section', '')} | {t['metadata'].get('chapter', '')} | "
                    f"Heading {t['metadata'].get('heading', '')} | distance {t.get('cosine_distance')}]\n{t['content']}"
                    for t in tariff_tables
                ]
            )
            if tariff_tables
            else "No tariff table chunks retrieved."
        )
        chapter_text_context = (
            "\n\n".join(
                [
                    f"[Chapter Text | {t['metadata'].get('section', '')} | {t['metadata'].get('chapter', '')} | "
                    f"distance {t.get('cosine_distance')}]\n{t['content']}"
                    for t in chapter_text
                ]
            )
            if chapter_text
            else "No chapter text chunks retrieved."
        )
        gri_context = (
            "\n\n".join([f"[{g['rule']}]\n{g['text']}" for g in gri_guidance])
            if gri_guidance
            else "No GRI guidance retrieved."
        )
        precedent_context = (
            "\n\n".join(
                [
                    f"- Advance Ruling [{p['order_number']}] (File: {p['source_file']} | distance {p.get('cosine_distance')}):\n{p['legal_text'][:800]}"
                    for p in precedents
                ]
            )
            if precedents
            else "No relevant advance rulings retrieved."
        )
        return {
            "tariff_table_context": tariff_table_context,
            "chapter_text_context": chapter_text_context,
            "gri_context": gri_context,
            "precedent_context": precedent_context,
        }

    def adjudicate_hierarchical(
        self,
        query: str,
        bundle: dict[str, list[dict[str, Any]]],
        temperature: float = 0.1,
    ) -> str:
        """Exact Hierarchical Customs RAG v0.80 Gemini adjudication format (Cell 85)."""
        ctx = self.format_hierarchical_context(bundle)

        system_msg = (
            "You are an expert Customs Classification Adjudicator under the WCO Harmonized System and Indian ITC-HS Schedule. "
            "Use the supplied tariff tables, chapter text, GRIs and advance-ruling extracts. Do not invent tariff codes, "
            "descriptions, duty rates or units. If evidence is insufficient to support an exact 8-digit code, say so. "
            "Assess the factual and legal applicability of each retrieved ruling. Format the output cleanly in GitHub-Flavored Markdown "
            "as a structured 'Customs Classification Adjudication Report' with Determined 8-Digit HS Code, Official Description, "
            "Standard Rate of Duty, Standard Unit, Primary GRI, Relevant Ruling Numbers, and numbered Legal Rationale & Tariff Analysis."
        )
        user_msg = f"""Commodity / Question to adjudicate:
"{query}"

Tariff table evidence:
{ctx['tariff_table_context']}

Chapter text:
{ctx['chapter_text_context']}

General Rules of Interpretation:
{ctx['gri_context']}

Advance rulings:
{ctx['precedent_context']}

Return the determined 8-digit code (only if supported), official description, duty rate, standard unit,
primary GRI, relevant ruling numbers, and a legal rationale."""

        if self._client is None:
            return self._generate_locally(query, bundle)

        try:
            answer = self.generate_text(
                system_msg,
                user_msg,
                stage_label="RAG_v0.80_ADJUDICATE",
                temperature=temperature,
                max_output_tokens=2048,
            )
            if answer:
                return answer
        except Exception as exc:
            log_trace(
                "LLM_FALLBK",
                "AI-API -> LOCAL",
                f"Gemini adjudication failed ({exc}); returning retrieved local summary",
                level="WARN",
            )
        return self._generate_locally(query, bundle)

    def _generate_locally(self, query: str, bundle: dict[str, list[dict[str, Any]]]) -> str:
        tables = bundle.get("tariff_tables") or []
        texts = bundle.get("chapter_text") or []
        if not tables and not texts:
            return "I could not find relevant information for that question in the ChromaDB collections."
        snippets = "\n\n".join([t["content"][:900] for t in (tables[:2] + texts[:1])])
        return (
            f"### Retrieved ITC-HS Evidence (Offline Summary)\n\n"
            f"**Query:** {query}\n\n{snippets}\n\n"
            "*Note: Gemini synthesis was unavailable, showing top retrieved ChromaDB chunks directly.*"
        )

    def generate(self, query: str, context: str) -> str:
        """Backward-compatible wrapper for simple unit test mocks."""
        if not context:
            return "I could not find relevant information for that question in the vector database."
        if self._client is None:
            return f"Based on the retrieved context, here is a likely answer:\n\n{context[:3000]}"
        return self.generate_text(
            "You are a precise document assistant. Answer the user's question using ONLY the provided context.",
            f"Context:\n{context}\n\nQuestion: {query}",
            stage_label="LEGACY_RAG",
        )
