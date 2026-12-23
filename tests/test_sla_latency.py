"""Latency SLA benchmark tests.

Target metrics from architecture specification:
- URL lexical profiler (LightGBM): <5 ms median
- Quantized DistilBERT text intent model (INT8 ONNX): <45 ms p95
- Tier-1 synchronous pipeline end-to-end: <50 ms median (steady-state warm cache)

Tests skip gracefully only if the gitignored INT8 ONNX text weights are absent.
"""

import asyncio
import statistics
import time
from pathlib import Path

import pytest

from core.config import settings
from core.schemas import EmailPayload
from services.gateway.router import _ensure_runtime_models, scan_inline
from services.tier1_models.text_engine import DistilBertTextEngine
from services.tier1_models.url_engine import LexicalURLEngine


def _measure_ms(fn, runs: int = 20) -> list[float]:
    # Warm-up calls exclude one-time model/tokenizer init overhead
    for _ in range(3):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


@pytest.mark.sla
def test_url_engine_sla_target():
    """Verify lexical URL LightGBM engine satisfies the <5 ms median target latency."""
    engine = LexicalURLEngine()
    assert engine.is_loaded, "LightGBM URL artifact should be loaded"
    test_url = "https://secure-login.update-credential-verification.top/auth?token=xyz123"

    samples = _measure_ms(lambda: engine.predict_proba(test_url), runs=30)
    median_ms = statistics.median(samples)
    assert median_ms < settings.URL_MODEL_TIMEOUT_MS, (
        f"URL engine median took {median_ms:.2f} ms (target <{settings.URL_MODEL_TIMEOUT_MS} ms)"
    )


@pytest.mark.sla
def test_text_engine_sla_target():
    """Verify INT8 ONNX DistilBERT satisfies the <45 ms p95 target latency when weights exist."""
    weights_dir = Path(settings.MODEL_REGISTRY_PATH) / "text_engine"
    if not (weights_dir / "model_int8.onnx").is_file():
        pytest.skip("Gitignored text_engine/model_int8.onnx weights not present.")

    engine = DistilBertTextEngine(model_path=settings.MODEL_REGISTRY_PATH)
    engine.load_model()
    subject = "Action Required"
    body = "Please review this link immediately: https://phishing-domain.example.com/login"

    samples = sorted(_measure_ms(lambda: engine.predict_proba(body, subject), runs=20))
    p95_ms = samples[int(0.95 * (len(samples) - 1))]
    assert p95_ms < settings.TEXT_MODEL_TIMEOUT_MS, (
        f"Text engine p95 took {p95_ms:.2f} ms (target <{settings.TEXT_MODEL_TIMEOUT_MS} ms)"
    )


@pytest.mark.sla
def test_tier1_pipeline_sla_target():
    """Verify end-to-end Tier-1 synchronous processing satisfies the <50 ms median target SLA."""
    weights_dir = Path(settings.MODEL_REGISTRY_PATH) / "text_engine"
    if not (weights_dir / "model_int8.onnx").is_file():
        pytest.skip("Gitignored text_engine/model_int8.onnx weights not present.")

    _ensure_runtime_models()
    payload = EmailPayload(
        subject="Action Required",
        body_plain="Please review this link immediately: https://phishing-domain.example.com/login",
    )

    samples = _measure_ms(lambda: asyncio.run(scan_inline(payload)), runs=20)
    median_ms = statistics.median(samples)
    assert median_ms < settings.TIER1_TIMEOUT_MS, (
        f"Tier-1 pipeline median took {median_ms:.2f} ms (target <{settings.TIER1_TIMEOUT_MS} ms)"
    )
