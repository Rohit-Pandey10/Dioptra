"""API router definitions for the Dioptra gateway service."""

import logging
import re

from fastapi import APIRouter

from core.config import settings
from core.schemas import (
    EmailPayload,
    ModalityScores,
    ParsedEmail,
    SandboxResult,
    Verdict,
    VerdictStatus,
)
from services.parser.header_auth import extract_authentication_results
from services.parser.mime_parser import extract_urls, parse_mime_email
from services.tier1_models.meta_fusion import fuse_modalities

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["dioptra"])

# Keywords commonly indicative of phishing/coercive urgency in text stubs
_SUSPICIOUS_TEXT_PATTERNS = re.compile(
    r"\b(urgent|immediate|suspended|suspend|expire|password|credentials|verify|reactivate|wire transfer|gift card|banking|login)\b",
    re.IGNORECASE,
)


def _compute_stub_email_score(parsed: ParsedEmail) -> float:
    """Evaluate Tier-1 text model stub probability based on parsed email content and auth."""
    score = 0.10

    # Authentication failures elevate prior
    if parsed.auth.spf in ("fail", "softfail"):
        score += 0.30
    if parsed.auth.dmarc == "fail":
        score += 0.20

    combined_text = f"{parsed.subject} {parsed.body_plain}"
    matches = len(_SUSPICIOUS_TEXT_PATTERNS.findall(combined_text))
    if matches > 0:
        score += min(0.50, 0.15 * matches)

    return float(max(0.0, min(1.0, round(score, 4))))


def _compute_stub_url_score(urls: list[str]) -> float:
    """Evaluate Tier-1 lexical URL stub probability for candidate URLs."""
    if not urls:
        return 0.0

    max_url_score = 0.10
    for u in urls:
        score = 0.10
        u_lower = u.lower()
        if any(kw in u_lower for kw in ("login", "verify", "secure", "account", "update", "auth", "signin")):
            score += 0.35
        if any(tld in u_lower for tld in (".top", ".xyz", ".ru", ".buzz", ".tk")):
            score += 0.30
        if len(u) > 75:
            score += 0.15
        max_url_score = max(max_url_score, score)

    return float(max(0.0, min(1.0, round(max_url_score, 4))))


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint for container probes."""
    return {"status": "ok", "service": "dioptra-gateway"}


@router.post("/scan/inline", response_model=Verdict)
async def scan_inline(payload: EmailPayload) -> Verdict:
    """Accepts an email payload (.eml or parsed fields), runs Tier 1 checks,

    evaluates meta-fusion with modality presence mask, applies tri-state routing,
    and enqueues Tier 2 when in the ambiguous band.
    """
    # 1. Parse inbound email (.eml MIME string or explicit fields)
    if payload.raw_eml:
        parsed: ParsedEmail = parse_mime_email(payload.raw_eml)
    else:
        auth = extract_authentication_results(payload.headers)
        parsed = ParsedEmail(
            message_id=payload.message_id,
            sender=payload.sender or "",
            recipient=payload.recipient or "",
            subject=payload.subject or "",
            body_plain=payload.body_plain or "",
            body_html=payload.body_html,
            headers=payload.headers,
            auth=auth,
        )
        if payload.body_plain or payload.body_html:
            parsed.extracted_urls = extract_urls(parsed.body_plain, parsed.body_html)

    # 2. Tier 1 Model Scoring (text intent + lexical URL)
    p_email = _compute_stub_email_score(parsed)

    has_urls = len(parsed.extracted_urls) > 0
    if has_urls:
        p_url = _compute_stub_url_score(parsed.extracted_urls)
        m_url = 1
    else:
        p_url = None
        m_url = 0

    # Tier 2 DOM is not yet evaluated in Tier 1 inline scan
    scores = ModalityScores(
        p_email=p_email,
        p_url=p_url,
        p_dom=None,
        modality_mask=[1, m_url, 0],
    )

    # 3. Decision-Level Late Fusion (Probabilistic-OR + tri-state routing)
    verdict: Verdict = fuse_modalities(scores, tier=1)

    # 4. Asynchronous Tier-2 Sandbox Queueing
    if verdict.status == VerdictStatus.AMBIGUOUS and has_urls:
        target_url = parsed.extracted_urls[0]
        verdict.queued_for_tier2 = True
        try:
            from services.tier2_sandbox.celery_app import investigate_url_task

            callback_url = f"http://{settings.GATEWAY_HOST}:{settings.GATEWAY_PORT}/api/v1/sandbox/callback"
            investigate_url_task.delay(url=target_url, callback_url=callback_url)
            logger.info("Enqueued Tier-2 sandbox task for URL: %s", target_url)
        except Exception as exc:
            # Graceful queueing log if Redis broker is offline during unit testing
            logger.debug("Celery dispatch deferred (broker offline or testing): %s", exc)

    return verdict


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

    p_dom = result.p_dom if result.p_dom is not None else 0.0
    reasons: list[str] = []

    if result.has_password_input:
        reasons.append("Webpage contains credential input field (<input type=password>)")
    if result.external_form_actions:
        reasons.append(f"Webpage submits credentials to external domain: {result.external_form_actions[0]}")
    if result.anchor_domain_mismatches:
        reasons.append("Webpage contains deceptive anchor link domains")

    if not result.reachable:
        status = VerdictStatus.FLAG if result.error_message else VerdictStatus.PASS
        p_fused = 0.40
        reasons.append(f"Destination webpage unreachable: {result.error_message or 'timeout'}")
    else:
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
