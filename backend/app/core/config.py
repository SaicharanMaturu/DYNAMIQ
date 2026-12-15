"""Application configuration for DYNAMIQ backend."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
import tempfile

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]
if os.getenv("VERCEL") or not os.access(str(BACKEND_ROOT), os.W_OK):
    DEFAULT_DATA_DIR = Path(tempfile.gettempdir()) / "dynamiq_data"
else:
    DEFAULT_DATA_DIR = BACKEND_ROOT / "data"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DYNAMIQ"
    app_title: str = (
        "Intelligent Computational Mechanics: A Unified Platform for "
        "Mathematical Derivation, Physics Simulation and AI-Based Physical Law Discovery"
    )
    app_version: str = "1.0.0"

    data_dir: Path = Field(default=DEFAULT_DATA_DIR)
    database_url: str | None = Field(default=None)

    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    cors_origins: str = Field(default="http://localhost:3000,http://127.0.0.1:3000")

    @property
    def resolved_data_dir(self) -> Path:
        path = Path(self.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def upload_dir(self) -> Path:
        path = self.resolved_data_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def dataset_dir(self) -> Path:
        path = self.resolved_data_dir / "datasets"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_path = self.resolved_data_dir / "dynamiq.db"
        return f"sqlite:///{db_path.as_posix()}"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def gemini_configured(self) -> bool:
        key = self.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return bool(key and key.strip())

    def get_gemini_key(self) -> str | None:
        key = self.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if key and key.strip():
            return key.strip()
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
