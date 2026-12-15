"""Pytest fixtures for DYNAMIQ backend test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture()
def temp_workspace_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate SQLite DB, upload dir, and Gemini config per test session."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "test_dynamiq.db"

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    from app.core import config, database
    config.get_settings.cache_clear()
    database._engine = None
    database._SessionLocal = None
    database.init_db()
    yield data_dir
    config.get_settings.cache_clear()


@pytest.fixture()
def api_client(temp_workspace_env: Path):
    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client
