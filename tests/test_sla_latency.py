"""Latency SLA benchmark tests.

Target metrics from architecture specification:
- URL lexical profiler: <5 ms
- Quantized text intent model: <45 ms
- Tier-1 synchronous pipeline: <50 ms

Note: These are engineering targets to be measured on real hardware once model weights
are integrated. Tests are marked skipped in Phase 1 per project rules.
"""

import time

import pytest

from core.config import settings


@pytest.mark.sla
@pytest.mark.skip(
    reason="Real models not yet present (Phase 1 stubs). Latency targets (<5 ms URL, <45 ms text, <50 ms pipeline) must be measured against real ONNX sessions."
)
def test_url_engine_sla_target():
    """Verify lexical URL engine satisfies the <5 ms target latency."""
    from services.tier1_models.url_engine import LexicalURLEngine

    engine = LexicalURLEngine()
    test_url = "https://secure-login.update-credential-verification.top/auth?token=xyz123"

    start = time.perf_counter()
    _ = engine.predict_proba(test_url)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < settings.URL_MODEL_TIMEOUT_MS, f"URL engine took {elapsed_ms:.2f} ms"


@pytest.mark.sla
@pytest.mark.skip(
    reason="Real models not yet present (Phase 1 stubs). Latency targets (<50 ms pipeline) must be measured against real ONNX sessions."
)
def test_tier1_pipeline_sla_target():
    """Verify end-to-end Tier 1 synchronous processing satisfies the <50 ms target SLA."""
    from core.schemas import EmailPayload
    from services.gateway.router import scan_inline

    payload = EmailPayload(
        subject="Action Required",
        body_plain="Please review this link immediately: https://phishing-domain.example.com/login",
    )

    start = time.perf_counter()
    _ = scan_inline(payload)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < settings.TIER1_TIMEOUT_MS, f"Tier 1 pipeline took {elapsed_ms:.2f} ms"
