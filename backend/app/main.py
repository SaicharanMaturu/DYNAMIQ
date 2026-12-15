"""DYNAMIQ FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.database import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.resolved_data_dir
    settings.upload_dir
    settings.dataset_dir
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DYNAMIQ Scientific Computational Mechanics API",
        description=settings.app_title,
        version=settings.app_version,
        lifespan=lifespan,
    )
    origins = settings.cors_origin_list
    if "*" in origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origin_regex=".*",
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    else:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.include_router(router)

    @app.get("/")
    def root_index():
        return {
            "app": settings.app_name,
            "status": "ok",
            "version": settings.app_version,
            "health": "/api/health",
            "docs": "/docs",
        }

    return app


app = create_app()
