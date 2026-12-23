"""API router definitions for the Dioptra gateway service."""

import logging
import re
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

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
from services.parser.mime_parser import extract_urls, html_to_text, parse_mime_email
from services.tier1_models.meta_fusion import fuse_modalities, load_meta_fusion_artifact
from services.tier1_models.text_engine import DistilBertTextEngine
from services.tier1_models.url_engine import LexicalURLEngine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["dioptra"])

# ponytail: in-memory single-process Tier-1 score cache (ceiling: 10k pending scans, single replica);
# upgrade to Redis (settings.REDIS_URL) with TTL when running multiple gateway replicas.
_MAX_PENDING_SCANS = 10_000
_pending_tier1_scores: OrderedDict[str, ModalityScores] = OrderedDict()

# Cached runtime model handles (initialized lazily so ASGI tests work without lifespan)
_runtime_initialized = False
_meta_fusion_artifact: dict[str, Any] | None = None
_text_engine: DistilBertTextEngine | None = None
_url_engine: LexicalURLEngine | None = None


def reset_runtime_models() -> None:
    """Reset cached runtime model handles (used by tests or hot-reload hooks)."""
    global _runtime_initialized, _meta_fusion_artifact, _text_engine, _url_engine
    _runtime_initialized = False
    _meta_fusion_artifact = None
    _text_engine = None
    _url_engine = None


def _ensure_runtime_models() -> None:
    """Load real Tier-1 engines and meta_fusion.json from MODEL_REGISTRY_PATH when available."""
    global _runtime_initialized, _meta_fusion_artifact, _text_engine, _url_engine
    if _runtime_initialized:
        return
    _runtime_initialized = True

    registry = Path(settings.MODEL_REGISTRY_PATH)

    artifact_path = registry / "meta_fusion.json"
    if artifact_path.is_file():
        try:
            _meta_fusion_artifact = load_meta_fusion_artifact(artifact_path)
            logger.info("Loaded meta-fusion artifact from %s", artifact_path)
        except Exception as exc:
            logger.warning("Skipping meta-fusion artifact %s: %s", artifact_path, exc)

    try:
        candidate_text = DistilBertTextEngine(model_path=str(registry))
        candidate_text.load_model()
        _text_engine = candidate_text
        logger.info("Loaded DistilBertTextEngine from %s", registry)
    except (NotImplementedError, FileNotFoundError):
        _text_engine = None
    except Exception as exc:
        logger.warning("Falling back to text stub (DistilBertTextEngine failed): %s", exc)
        _text_engine = None

    try:
        candidate_url = LexicalURLEngine(model_path=str(registry))
        candidate_url.load_model()
        _url_engine = candidate_url
        logger.info("Loaded LexicalURLEngine from %s", registry)
    except (NotImplementedError, FileNotFoundError):
        _url_engine = None
    except Exception as exc:
        logger.warning("Falling back to URL stub (LexicalURLEngine failed): %s", exc)
        _url_engine = None


def _fuse_with_runtime_artifact(scores: ModalityScores, *, tier: int) -> Verdict:
    """Run fuse_modalities with loaded production artifact if available, else Probabilistic-OR."""
    _ensure_runtime_models()
    if _meta_fusion_artifact is None:
        return fuse_modalities(scores, tier=tier)
    return fuse_modalities(
        scores,
        weights=_meta_fusion_artifact["weights"],
        meta_coefficients=_meta_fusion_artifact["meta_coefficients"],
        tier=tier,
        calibrators=_meta_fusion_artifact["calibrators"],
    )


# Keywords commonly indicative of phishing/coercive urgency in text stubs
_SUSPICIOUS_TEXT_PATTERNS = re.compile(
    r"\b(urgent|immediate|suspended|suspend|expire|password|credentials|verify|reactivate|wire transfer|gift card|banking|login)\b",
    re.IGNORECASE,
)


def _store_pending_scores(scan_id: str, scores: ModalityScores) -> None:
    """Save Tier-1 modality scores so Tier-2 sandbox callbacks can re-fuse them."""
    _pending_tier1_scores[scan_id] = scores
    _pending_tier1_scores.move_to_end(scan_id)
    while len(_pending_tier1_scores) > _MAX_PENDING_SCANS:
        _pending_tier1_scores.popitem(last=False)


def _pop_pending_scores(scan_id: str | None) -> ModalityScores | None:
    """Retrieve and remove stored Tier-1 modality scores for a scan_id."""
    if not scan_id:
        return None
    return _pending_tier1_scores.pop(scan_id, None)


def _build_callback_url() -> str:
    """Return a routable callback URL for Tier-2 sandbox workers."""
    if settings.GATEWAY_CALLBACK_BASE_URL:
        base = settings.GATEWAY_CALLBACK_BASE_URL.rstrip("/")
        return f"{base}/api/v1/sandbox/callback"

    host = settings.GATEWAY_HOST
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{settings.GATEWAY_PORT}/api/v1/sandbox/callback"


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
        if any(
            kw in u_lower
            for kw in ("login", "verify", "secure", "account", "update", "auth", "signin")
        ):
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
        body_plain = payload.body_plain or ""
        if not body_plain.strip() and payload.body_html:
            body_plain = html_to_text(payload.body_html)
        parsed = ParsedEmail(
            message_id=payload.message_id,
            sender=payload.sender or "",
            recipient=payload.recipient or "",
            subject=payload.subject or "",
            body_plain=body_plain,
            body_html=payload.body_html,
            headers=payload.headers,
            auth=auth,
        )
        if body_plain or payload.body_html:
            parsed.extracted_urls = extract_urls(body_plain, payload.body_html)

    # 2. Tier 1 Model Scoring (uses real engines when loaded, else stub fallbacks)
    _ensure_runtime_models()
    has_email_text = bool(parsed.subject.strip() or parsed.body_plain.strip())
    if has_email_text:
        if _text_engine is not None:
            p_email: float | None = float(
                _text_engine.predict_proba(parsed.body_plain, parsed.subject)
            )
        else:
            p_email = _compute_stub_email_score(parsed)
        m_email = 1
    else:
        p_email = None
        m_email = 0

    has_urls = len(parsed.extracted_urls) > 0
    if has_urls:
        if _url_engine is not None:
            url_probs = _url_engine.predict_batch(parsed.extracted_urls)
            p_url: float | None = float(max(url_probs))
        else:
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
        modality_mask=[m_email, m_url, 0],
    )

    # 3. Decision-Level Late Fusion (artifact calibrators + stacker if loaded, else Probabilistic-OR)
    verdict: Verdict = _fuse_with_runtime_artifact(scores, tier=1)

    # 4. Asynchronous Tier-2 Sandbox Queueing
    if verdict.status == VerdictStatus.AMBIGUOUS and has_urls:
        target_url = parsed.extracted_urls[0]
        scan_id = parsed.message_id or uuid.uuid4().hex
        _store_pending_scores(scan_id, scores)
        verdict.queued_for_tier2 = True
        try:
            from services.tier2_sandbox.celery_app import investigate_url_task

            callback_url = _build_callback_url()
            # retry=False prevents offline Redis broker retries from blocking the <50 ms Tier-1 SLA
            investigate_url_task.apply_async(
                kwargs={
                    "url": target_url,
                    "callback_url": callback_url,
                    "scan_id": scan_id,
                },
                retry=False,
            )
            logger.info(
                "Enqueued Tier-2 sandbox task for URL: %s (scan_id=%s)", target_url, scan_id
            )
        except Exception as exc:
            # Graceful queueing log if Redis broker is offline during unit testing
            logger.debug("Celery dispatch deferred (broker offline or testing): %s", exc)

    return verdict


@router.post("/sandbox/callback", response_model=Verdict)
async def sandbox_callback(result: SandboxResult) -> Verdict:
    """Webhook callback triggered by the asynchronous Tier-2 Playwright sandbox

    upon completion of webpage DOM inspection. Re-fuses DOM results with any
    stored Tier-1 scores via fuse_modalities.
    """
    logger.info(
        "Received sandbox callback for URL: %s (scan_id=%s, reachable=%s, m_dom=%s)",
        result.url,
        result.scan_id,
        result.reachable,
        result.m_dom,
    )

    tier1_scores = _pop_pending_scores(result.scan_id)
    p_email = tier1_scores.p_email if tier1_scores else None
    m_email = tier1_scores.m_email if tier1_scores else 0
    p_url = tier1_scores.p_url if tier1_scores else None
    m_url = tier1_scores.m_url if tier1_scores else 0

    has_dom = result.reachable and result.m_dom == 1 and result.p_dom is not None
    p_dom = result.p_dom if has_dom else None
    m_dom = 1 if has_dom else 0

    merged_scores = ModalityScores(
        p_email=p_email,
        p_url=p_url,
        p_dom=p_dom,
        modality_mask=[m_email, m_url, m_dom],
    )
    verdict = _fuse_with_runtime_artifact(merged_scores, tier=2)

    dom_reasons: list[str] = []
    if not result.reachable:
        dom_reasons.append(f"Destination webpage unreachable: {result.error_message or 'timeout'}")
    if result.has_password_input:
        dom_reasons.append("Webpage contains credential input field (<input type=password>)")
    if result.external_form_actions:
        dom_reasons.append(
            f"Webpage submits credentials to external domain: {result.external_form_actions[0]}"
        )
    if result.anchor_domain_mismatches:
        dom_reasons.append("Webpage contains deceptive anchor link domains")

    verdict.reasons = dom_reasons + verdict.reasons
    return verdict
