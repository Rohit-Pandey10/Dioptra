"""Celery application configuration and task handlers for asynchronous Tier 2 sandboxing."""

import asyncio
import logging

from celery import Celery

from core.config import settings
from services.tier2_sandbox.dom_scorer import DOMScorer
from services.tier2_sandbox.playwright_worker import run_sandbox_investigation

logger = logging.getLogger(__name__)

celery_app = Celery(
    "dioptra_sandbox",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    broker_connection_retry=False,
    broker_transport_options={
        "socket_connect_timeout": 0.5,
        "socket_timeout": 0.5,
    },
)


@celery_app.task(name="tasks.investigate_url", bind=True)
def investigate_url_task(
    self,
    url: str,
    callback_url: str | None = None,
    scan_id: str | None = None,
) -> dict:
    """Celery task to dispatch Playwright DOM investigation for ambiguous URLs.

    Args:
        url: Ambiguous URL identified in Tier 1.
        callback_url: Optional webhook URL to POST SandboxResult upon completion.
        scan_id: Optional Tier-1 scan correlation ID echoed back in SandboxResult.

    Returns:
        Serialized SandboxResult dictionary.
    """
    logger.info("Starting sandbox investigation task for URL: %s", url)

    # Run Playwright async worker in event loop
    result = asyncio.run(run_sandbox_investigation(url))
    result.scan_id = scan_id

    # Score extracted DOM structure if reachable
    if result.m_dom == 1 and result.dom_features:
        scorer = DOMScorer()
        result.p_dom = scorer.score_dom(result.dom_features)

    # Optional webhook callback notification to gateway
    if callback_url:
        try:
            import httpx

            with httpx.Client(timeout=10.0) as client:
                client.post(callback_url, json=result.model_dump())
        except Exception as err:
            logger.error("Failed to POST sandbox callback to %s: %s", callback_url, err)

    return result.model_dump()
