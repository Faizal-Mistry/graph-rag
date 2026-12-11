"""Settings loaded from the .env file at the project root."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Names of the indexes the app creates and the retrievers query.
CHUNK_VECTOR_INDEX = "chunk_embeddings"
CHUNK_FULLTEXT_INDEX = "chunk_fulltext"

REQUIRED_VARS = ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "GOOGLE_API_KEY")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    google_api_key: str
    llm_model: str
    embedding_model: str
    embedding_dimensions: int
    llm_requests_per_minute: float
    documents_dir: Path
    filings_csv: Path
    holdings_csv: Path
    csv_loader: str  # 'code' (ingest loads the CSVs) or 'console' (Aura Data Importer)
    tenk_sections: tuple[str, ...]
    max_chars_per_section: int
    chunk_size: int
    chunk_overlap: int
    memory_user: str  # whose memory to use
    memory_history_messages: int  # recent messages given to the LLM


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _path(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    missing = [name for name in REQUIRED_VARS if not os.getenv(name)]
    if missing:
        raise ConfigError(
            "Missing settings: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    sections = os.getenv("TENK_SECTIONS", "Item1,Item1a,Item7")
    csv_loader = os.getenv("CSV_LOADER", "code").strip().lower()
    if csv_loader not in ("code", "console"):
        raise ConfigError(f"CSV_LOADER must be 'code' or 'console', got {csv_loader!r}")

    return Settings(
        neo4j_uri=os.environ["NEO4J_URI"],
        neo4j_username=os.environ["NEO4J_USERNAME"],
        neo4j_password=os.environ["NEO4J_PASSWORD"],
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        google_api_key=os.environ["GOOGLE_API_KEY"],
        llm_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dimensions=_int("EMBEDDING_DIMENSIONS", 768),
        llm_requests_per_minute=float(os.getenv("LLM_REQUESTS_PER_MINUTE", "8")),
        documents_dir=_path("DOCUMENTS_DIR", "data/form10k-sample"),
        filings_csv=_path("FILINGS_CSV", "data/Company_Filings.csv"),
        holdings_csv=_path("HOLDINGS_CSV", "data/Asset_Manager_Holdings.csv"),
        csv_loader=csv_loader,
        tenk_sections=tuple(x.strip() for x in sections.split(",") if x.strip()),
        max_chars_per_section=_int("MAX_CHARS_PER_SECTION", 15000),
        chunk_size=_int("CHUNK_SIZE", 4000),
        chunk_overlap=_int("CHUNK_OVERLAP", 200),
        memory_user=os.getenv("MEMORY_USER", "").strip() or "default",
        memory_history_messages=_int("MEMORY_HISTORY_MESSAGES", 10),
    )
