from __future__ import annotations

from contextvars import ContextVar
import json
import sys
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_SENSITIVE_KEYWORDS = ("key", "secret", "token", "password", "authorization")


def _mask_secret(value: str) -> str:
    if len(value) <= 10:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def sanitize_value(value: Any, *, max_str: int = 1200) -> Any:
    """Recursively sanitize secrets and bound overly long strings for live logs."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if any(word in str(k).lower() for word in _SENSITIVE_KEYWORDS) and isinstance(v, str):
                sanitized[k] = _mask_secret(v)
            else:
                sanitized[k] = sanitize_value(v, max_str=max_str)
        return sanitized
    if isinstance(value, list):
        return [sanitize_value(item, max_str=max_str) for item in value[:20]]
    if isinstance(value, str):
        compact = value.replace("\r\n", "\n")
        if len(compact) > max_str:
            return f"{compact[:max_str]}... [truncated, total={len(compact)} chars]"
        return compact
    return value


def log_trace(
    stage: str,
    flow: str,
    message: str,
    *,
    data: Any = None,
    level: str = "INFO",
    req_id: str | None = None,
) -> None:
    """Emit an unbuffered, single/multi-line trace entry to stdout for rolling logs."""
    active_req_id = req_id or request_id_var.get() or "-"
    prefix = f"[{level:<5}] [{active_req_id}] [{stage:<9}] [{flow:<22}]"
    lines = [f"{prefix} {message}"]

    if data is not None:
        safe_data = sanitize_value(data)
        if isinstance(safe_data, (dict, list)):
            formatted = json.dumps(safe_data, ensure_ascii=False, indent=2)
            for data_line in formatted.splitlines():
                lines.append(f"{prefix}   {data_line}")
        else:
            for data_line in str(safe_data).splitlines():
                lines.append(f"{prefix}   {data_line}")

    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
