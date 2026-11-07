"""API router definitions for the Dioptra gateway service."""

import logging

from fastapi import APIRouter

from core.config import settings
from core.schemas import EmailPayload, SandboxResult, Verdict, VerdictStatus

logger = logging.getLogger(__name__)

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
    raise NotImplementedError("Tier-1 inline scanning pipeline is implemented in Phase 3.")


@router.post("/sandbox/callback", response_model=Verdict)
async def sandbox_callback(result: SandboxResult) -> Verdict:
    """Webhook callback triggered by the asynchronous Tier-2 Playwright sandbox

    upon completion of webpage DOM inspection. Updates the verdict and re-fuses scores.
    """
    logger.info(
        "Received sandbox callback for URL: %s (reachable=%s, m_dom=%s)",
        result.url,
        result.reachable,
        result.m_dom,
    )

    # Determine updated score based on DOM findings
    p_dom = result.p_dom if result.p_dom is not None else 0.0
    reasons: list[str] = []

    if result.has_password_input:
        reasons.append("Webpage contains credential input field (<input type=password>)")
    if result.external_form_actions:
        reasons.append(
            f"Webpage submits credentials to external domain: {result.external_form_actions[0]}"
        )
    if result.anchor_domain_mismatches:
        reasons.append("Webpage contains deceptive anchor link domains")

    if not result.reachable:
        status = VerdictStatus.FLAG if result.error_message else VerdictStatus.PASS
        p_fused = 0.40  # Ambiguous / unresolvable
        reasons.append(f"Destination webpage unreachable: {result.error_message or 'timeout'}")
    else:
        # Tri-state threshold routing with Tier-2 DOM evidence
        p_fused = p_dom
        if p_fused > settings.P_BLOCK:
            status = VerdictStatus.BLOCK
            reasons.append(f"High-risk DOM structural evidence (p_dom={p_fused:.2f})")
        elif p_fused < settings.P_PASS:
            status = VerdictStatus.PASS
            reasons.append(f"Low-risk DOM inspection (p_dom={p_fused:.2f})")
        else:
            status = VerdictStatus.FLAG
            reasons.append(f"Suspicious webpage elements detected (p_dom={p_fused:.2f})")

    return Verdict(
        status=status,
        p_fused=round(p_fused, 4),
        reasons=reasons,
        tier=2,
        queued_for_tier2=False,
    )
