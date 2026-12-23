"""Tests for the gateway Tier-2 sandbox callback endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient

from core.schemas import EmailPayload, SandboxResult, VerdictStatus
from services.gateway.app import app


@pytest.mark.asyncio
async def test_sandbox_callback_high_risk():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sandbox_result = SandboxResult(
            url="http://phish.example.com",
            final_url="http://phish.example.com/login",
            reachable=True,
            status_code=200,
            has_password_input=True,
            external_form_actions=["http://dropzone.attacker.net/harvest"],
            anchor_domain_mismatches=[
                {"claimed_domain": "paypal.com", "target_domain": "attacker.net"}
            ],
            p_dom=0.92,
            m_dom=1,
        )

        response = await client.post(
            "/api/v1/sandbox/callback",
            json=sandbox_result.model_dump(),
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == VerdictStatus.BLOCK.value
        assert data["tier"] == 2
        assert data["p_fused"] == 0.92
        assert data["modality_scores"]["modality_mask"] == [0, 0, 1]
        assert len(data["reasons"]) > 0


@pytest.mark.asyncio
async def test_sandbox_callback_unreachable_without_tier1_returns_no_evidence():
    """Standalone unreachable callback (no Tier-1 scores, m_dom=0) must return NO_EVIDENCE, never PASS or hardcoded 0.40."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        for err in ("DNS resolution failed", None):
            sandbox_result = SandboxResult(
                url="http://offline-domain.invalid",
                reachable=False,
                m_dom=0,
                error_message=err,
            )

            response = await client.post(
                "/api/v1/sandbox/callback",
                json=sandbox_result.model_dump(),
            )

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == VerdictStatus.NO_EVIDENCE.value
            assert data["p_fused"] is None
            assert data["tier"] == 2
            assert data["modality_scores"]["modality_mask"] == [0, 0, 0]
            assert "unreachable" in data["reasons"][0].lower()


@pytest.mark.asyncio
async def test_sandbox_callback_refuses_with_tier1_scores(monkeypatch):
    """Tier-2 callback must re-fuse DOM probability with stored Tier-1 email & URL scores."""
    dispatched: dict[str, object] = {}

    def _fake_delay(*, url: str, callback_url: str | None = None, scan_id: str | None = None):
        dispatched.update({"url": url, "callback_url": callback_url, "scan_id": scan_id})

    from services.tier2_sandbox.celery_app import investigate_url_task

    monkeypatch.setattr(investigate_url_task, "delay", _fake_delay)

    scan_id = "<refuse-test-001@corp.local>"
    payload = EmailPayload(
        message_id=scan_id,
        sender="alerts@partner.com",
        recipient="user@corp.local",
        subject="Please verify your account",
        body_plain="Visit http://partner.com/verify-session to confirm.",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        t1_resp = await client.post("/api/v1/scan/inline", json=payload.model_dump())
        assert t1_resp.status_code == 200
        t1_data = t1_resp.json()
        assert t1_data["status"] == VerdictStatus.AMBIGUOUS.value
        assert t1_data["queued_for_tier2"] is True
        assert dispatched["scan_id"] == scan_id
        assert "0.0.0.0" not in str(dispatched["callback_url"])

        p_email = t1_data["modality_scores"]["p_email"]
        p_url = t1_data["modality_scores"]["p_url"]
        p_dom = 0.70

        sandbox_result = SandboxResult(
            url="http://partner.com/verify-session",
            scan_id=scan_id,
            reachable=True,
            status_code=200,
            has_password_input=True,
            p_dom=p_dom,
            m_dom=1,
        )
        t2_resp = await client.post(
            "/api/v1/sandbox/callback",
            json=sandbox_result.model_dump(),
        )
        assert t2_resp.status_code == 200
        t2_data = t2_resp.json()

        expected_p = 1.0 - (1.0 - p_email) * (1.0 - p_url) * (1.0 - p_dom)
        assert t2_data["tier"] == 2
        assert t2_data["modality_scores"]["modality_mask"] == [1, 1, 1]
        assert t2_data["p_fused"] == pytest.approx(expected_p)
        assert t2_data["p_fused"] > p_dom
        assert t2_data["status"] == VerdictStatus.BLOCK.value


@pytest.mark.asyncio
async def test_sandbox_callback_unreachable_preserves_tier1_risk(monkeypatch):
    """Unreachable Tier-2 page with stored Tier-1 scores must preserve Tier-1 fused risk (never hardcoded 0.40 or PASS)."""
    from services.tier2_sandbox.celery_app import investigate_url_task

    monkeypatch.setattr(investigate_url_task, "delay", lambda **kwargs: None)

    scan_id = "<unreachable-refuse-002@corp.local>"
    payload = EmailPayload(
        message_id=scan_id,
        sender="alerts@partner.com",
        recipient="user@corp.local",
        subject="Please verify your account",
        body_plain="Visit http://partner.com/verify-session to confirm.",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        t1_resp = await client.post("/api/v1/scan/inline", json=payload.model_dump())
        t1_data = t1_resp.json()
        assert t1_data["status"] == VerdictStatus.AMBIGUOUS.value

        sandbox_result = SandboxResult(
            url="http://partner.com/verify-session",
            scan_id=scan_id,
            reachable=False,
            m_dom=0,
            error_message=None,
        )
        t2_resp = await client.post(
            "/api/v1/sandbox/callback",
            json=sandbox_result.model_dump(),
        )
        assert t2_resp.status_code == 200
        t2_data = t2_resp.json()

        assert t2_data["tier"] == 2
        assert t2_data["status"] == VerdictStatus.FLAG.value
        assert t2_data["p_fused"] == pytest.approx(t1_data["p_fused"])
        assert t2_data["modality_scores"]["modality_mask"] == [1, 1, 0]
        assert "unreachable" in t2_data["reasons"][0].lower()
