"""API router definitions for the Dioptra gateway service."""

from fastapi import APIRouter

from core.schemas import EmailPayload, SandboxResult, Verdict

router = APIRouter(prefix="/api/v1", tags=["dioptra"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint for container probes."""
    return {"status": "ok", "service": "dioptra-gateway"}


@router.post("/scan/inline", response_model=Verdict)
async def scan_inline(payload: EmailPayload) -> Verdict:
    """Accepts an email payload (.eml or parsed fields), runs Tier 1 checks,

    evaluates meta-fusion, and returns an immediate inline verdict or queues Tier 2.
    """
    raise NotImplementedError("Tier-1 inline scanning pipeline is not yet implemented.")


@router.post("/sandbox/callback", response_model=Verdict)
async def sandbox_callback(result: SandboxResult) -> Verdict:
    """Webhook callback triggered by the asynchronous Tier-2 Playwright sandbox

    upon completion of webpage DOM inspection. Updates the verdict and re-fuses scores.
    """
    raise NotImplementedError("Tier-2 sandbox callback handler is not yet implemented.")
