import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(ROOT_DIR / ".env", override=False)


def _clean_env_secret(value: str | None, placeholders: tuple[str, ...] = ()) -> str | None:
    if not value:
        return None
    stripped = value.strip()
    if not stripped or stripped in placeholders or stripped.startswith(("your-", "your_")):
        return None
    return stripped

APP_TITLE = os.getenv("APP_TITLE", "TariffFlow AI v4 - Hierarchical Customs RAG & Agent API")
APP_VERSION = os.getenv("APP_VERSION", "4.0.0")
APP_ENV = os.getenv("APP_ENV", "development")
APP_PORT = int(os.getenv("APP_PORT", "8001"))

VECTOR_DB_BASE_URL = os.getenv("VECTOR_DB_BASE_URL", "http://127.0.0.1:8000")
COLL_DOCUMENT_CHUNKS = os.getenv("COLL_DOCUMENT_CHUNKS", "itc_document_chunks")
COLL_GRIS = os.getenv("COLL_GRIS", "itc_gris")
COLL_RULINGS = os.getenv("COLL_RULINGS", "itc_rulings")
DEFAULT_COLLECTION = os.getenv("DEFAULT_COLLECTION", COLL_DOCUMENT_CHUNKS)
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))

TOP_K_TABLES = int(os.getenv("TOP_K_TABLES", "3"))
TOP_K_TEXT = int(os.getenv("TOP_K_TEXT", "3"))
TOP_K_GRIS = int(os.getenv("TOP_K_GRIS", "2"))
TOP_K_RULINGS = int(os.getenv("TOP_K_RULINGS", "3"))
RULING_MAX_DISTANCE = float(os.getenv("RULING_MAX_DISTANCE", "0.95"))

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
ONNX_BGE_M3_REPO = os.getenv("ONNX_BGE_M3_REPO", "gpahal/bge-m3-onnx-int8")
ONNX_BGE_M3_FILE = os.getenv("ONNX_BGE_M3_FILE", "model_quantized.onnx")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
GEMINI_API_KEY = _clean_env_secret(
    os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    placeholders=("your-gemini-api-key-here", "put-your-api-key-here"),
)

DEFAULT_ENGINE_MODE = os.getenv("DEFAULT_ENGINE_MODE", "agent")
_raw_session_db = os.getenv("AGENT_SESSION_DB", str(BASE_DIR / "data" / "chat_sessions.sqlite"))
_session_db_path = Path(_raw_session_db)
AGENT_SESSION_DB = str(
    _session_db_path if _session_db_path.is_absolute() else (BASE_DIR / _session_db_path).resolve()
)
