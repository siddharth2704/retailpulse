from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    """All runtime settings, read from environment variables (see .env.example)."""

    db_path: Path = field(default_factory=lambda: Path(_env("RETAILPULSE_DB", str(ROOT / "data" / "retail.duckdb"))))
    knowledge_dir: Path = field(default_factory=lambda: PKG / "knowledge")
    # Any OpenAI-compatible endpoint: Groq (default), Ollama, vLLM, OpenAI.
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "openai/gpt-oss-120b"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or "")
    max_sql_retries: int = 2
    max_plan_steps: int = 3
    tracking: bool = field(default_factory=lambda: _env("RETAILPULSE_TRACKING", "1") == "1")
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    experiment: str = field(default_factory=lambda: _env("MLFLOW_EXPERIMENT", "retailpulse"))
