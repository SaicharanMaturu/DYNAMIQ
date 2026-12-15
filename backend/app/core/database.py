"""SQLite database models and session management for DYNAMIQ."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import JSON, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import get_settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative class."""


class ExperimentRecord(Base):
    """Stores complete scientific experiments and linked module summaries."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _new_id("exp"))
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    system_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), default="created", nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    parameters_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    initial_conditions_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    derivation_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    simulation_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    validation_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    discovery_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    deep_learning_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    vision_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    assistant_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class DatasetRecord(Base):
    """Stores trajectory datasets from simulations, vision tracking, or uploads."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _new_id("ds"))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    system_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    columns_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    data_json: Mapped[dict[str, list[float]]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelRunRecord(Base):
    """Stores ML/DL runs (SINDy, Parameter Estimation, PCAMD, LNN)."""

    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _new_id("run"))
    run_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    system_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    output_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ChatMessageRecord(Base):
    """Stores AI Scientific Assistant conversation turns and grounded context."""

    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: _new_id("msg"))
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), default="verified_fallback")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    verified_facts_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


_engine = None
_SessionLocal = None


def get_engine(database_url: str | None = None):
    global _engine, _SessionLocal
    if _engine is None or database_url is not None:
        url = database_url or get_settings().resolved_database_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(bind=engine)
        if database_url is None:
            _engine = engine
            _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
        return engine
    return _engine


def init_db(database_url: str | None = None) -> None:
    """Create tables if they do not exist."""
    get_engine(database_url)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding an active SQLAlchemy session."""
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
