"""Integration tests for Playwright sandbox worker against local fixture server."""

import pytest

from core.schemas import SandboxResult
from services.tier2_sandbox.dom_scorer import DOMScorer
from services.tier2_sandbox.playwright_worker import run_sandbox_investigation
from tests.sandbox.fixture_server import run_fixture_server


@pytest.fixture(scope="module")
def fixture_server_url():
    """Spin up local test fixture server on loopback."""
    gen = run_fixture_server()
    url = next(gen)
    yield url
    try:
        next(gen)
    except StopIteration:
        pass


@pytest.mark.asyncio
async def test_benign_page_inspection(fixture_server_url: str):
    """Verify that a benign page extracts cleanly and scores low risk."""
    target_url = f"{fixture_server_url}/benign"
    result: SandboxResult = await run_sandbox_investigation(
        target_url,
        allow_localhost=True,
    )

    assert result.reachable is True
    assert result.m_dom == 1
    assert result.status_code == 200
    assert result.has_password_input is False
    assert len(result.external_form_actions) == 0
    assert len(result.anchor_domain_mismatches) == 0

    # Rule-based fallback scores the minimal synthetic fixture low risk
    fallback_scorer = DOMScorer(model_path="/nonexistent/dom_lgbm.txt")
    assert fallback_scorer.is_loaded is False
    assert fallback_scorer.score_dom(result.dom_features) < 0.20

    # Real LightGBM artifact (when present) returns a valid calibrated probability
    real_scorer = DOMScorer()
    risk_score = real_scorer.score_dom(result.dom_features)
    assert 0.0 <= risk_score <= 1.0


@pytest.mark.asyncio
async def test_fake_login_page_inspection(fixture_server_url: str):
    """Verify that a credential harvesting page extracts password input,

    external form action, and anchor domain mismatch, scoring high risk.
    """
    target_url = f"{fixture_server_url}/fake-login"
    result: SandboxResult = await run_sandbox_investigation(
        target_url,
        allow_localhost=True,
    )

    assert result.reachable is True
    assert result.m_dom == 1
    assert result.has_password_input is True
    assert len(result.external_form_actions) == 1
    assert "attacker-harvest.xyz" in result.external_form_actions[0]

    assert len(result.anchor_domain_mismatches) == 1
    mismatch = result.anchor_domain_mismatches[0]
    assert mismatch["claimed_domain"] == "paypal.com"
    assert "malicious-dropzone.ru" in mismatch["target_domain"]

    scorer = DOMScorer()
    risk_score = scorer.score_dom(result.dom_features)
    assert risk_score >= 0.80


@pytest.mark.asyncio
async def test_slow_page_timeout(fixture_server_url: str):
    """Verify hard 5.0s navigation timeout: must return m_dom=0, never raise."""
    target_url = f"{fixture_server_url}/slow"
    # Use 2.0s timeout for test efficiency to verify timeout handling
    result: SandboxResult = await run_sandbox_investigation(
        target_url,
        allow_localhost=True,
        timeout_sec=2.0,
    )

    assert result.reachable is False
    assert result.m_dom == 0
    assert result.error_message is not None
    assert "Timeout" in result.error_message or "failed" in result.error_message.lower()


@pytest.mark.asyncio
async def test_unreachable_port():
    """Verify navigation to an unreachable port returns m_dom=0 without raising."""
    unreachable_url = "http://127.0.0.1:59998/offline"
    result: SandboxResult = await run_sandbox_investigation(
        unreachable_url,
        allow_localhost=True,
        timeout_sec=2.0,
    )

    assert result.reachable is False
    assert result.m_dom == 0
    assert result.error_message is not None


@pytest.mark.asyncio
async def test_redirect_to_internal_ip_blocked(fixture_server_url: str):
    """Verify that a page redirecting to a private/metadata IP is blocked on the hop."""
    target_url = f"{fixture_server_url}/redirect-internal"
    # Even with allow_localhost=True for the initial URL, the redirected IP (169.254.169.254)
    # is strictly disallowed and must be aborted!
    result: SandboxResult = await run_sandbox_investigation(
        target_url,
        allow_localhost=True,
    )

    assert result.reachable is False
    assert result.m_dom == 0
    assert result.error_message is not None
    assert (
        "SSRF" in result.error_message
        or "aborted" in result.error_message.lower()
        or "blocked" in result.error_message.lower()
    )
