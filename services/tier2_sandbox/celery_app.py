"""Celery application configuration for asynchronous Tier 2 sandboxing."""

from celery import Celery

from core.config import settings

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
)


@celery_app.task(name="tasks.investigate_url", bind=True)
def investigate_url_task(self, url: str) -> dict:
    """Celery task to dispatch Playwright DOM investigation for ambiguous URLs.

    Args:
        url: Ambiguous URL identified in Tier 1.

    Returns:
        Serialized SandboxResult dict.
    """
    raise NotImplementedError("Celery investigate_url_task is not yet implemented.")
