"""FastAPI application entry point."""

import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from src.api.routes import router
from src.config import get_settings, validate_llm_config
from src.db.session import init_db


def _configure_logging() -> None:
    """Configure loguru from settings."""
    settings = get_settings()
    logger.remove()
    logger.add(sys.stderr, level=settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: init DB on startup."""
    _configure_logging()
    validate_llm_config()
    init_db()
    logger.info("Risk Signal Platform API started")
    yield
    logger.info("Risk Signal Platform API shutting down")


app = FastAPI(
    title="Risk Signal Platform API",
    description="Real-time fraud risk scoring and LLM-powered investigation",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)
