"""FastAPI application factory for Dioptra Gateway."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from services.gateway.router import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle management."""
    # Phase 1 stub: Lifecycle initialization for caches or shared pools
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Dioptra Gateway",
        description="Explainable, Two-Tier Multi-Modal Phishing Detection Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
