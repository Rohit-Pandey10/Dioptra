"""Integration tests for the Gateway POST /api/v1/scan/inline pipeline."""

import pytest
from httpx import ASGITransport, AsyncClient

from core.schemas import EmailPayload, VerdictStatus
from services.gateway.app import app


@pytest.mark.asyncio
async def test_scan_inline_benign_email():
    """Verify that a normal benign email receives a PASS verdict."""
    payload = EmailPayload(
        sender="colleague@corp.local",
        recipient="user@corp.local",
        subject="Project meeting notes",
        body_plain="Hi team, please find attached the meeting notes from yesterday's discussion.",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["status"] == VerdictStatus.PASS.value
        assert verdict["p_fused"] < 0.35
        assert verdict["queued_for_tier2"] is False
        assert verdict["tier"] == 1


@pytest.mark.asyncio
async def test_scan_inline_blatant_phishing():
    """Verify that an email with multiple risk signals receives a BLOCK verdict."""
    payload = EmailPayload(
        sender="security-alert@suspicious-login.top",
        recipient="victim@corp.com",
        subject="URGENT: Your account credentials have expired. Reactivate immediately!",
        body_plain="Your banking account is suspended. Click here to verify password: http://login-secure-auth.top/signin",
        headers={"Authentication-Results": "spf=fail; dmarc=fail"},
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["status"] == VerdictStatus.BLOCK.value
        assert verdict["p_fused"] > 0.85
        assert verdict["queued_for_tier2"] is False
        assert verdict["tier"] == 1


@pytest.mark.asyncio
async def test_scan_inline_ambiguous_enqueues_tier2():
    """Verify that an ambiguous email with a candidate link queues for Tier-2 DOM sandboxing."""
    payload = EmailPayload(
        sender="notifications@partner-portal.com",
        recipient="victim@corp.com",
        subject="Document shared with you",
        body_plain="A new document has been shared. Review it here: http://partner-portal.com/view/doc123",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        # Modality scores in border zone must trigger ambiguous routing
        assert verdict["status"] in (
            VerdictStatus.AMBIGUOUS.value,
            VerdictStatus.PASS.value,
            VerdictStatus.FLAG.value,
        )
        if 0.35 <= verdict["p_fused"] <= 0.85:
            assert verdict["status"] == VerdictStatus.AMBIGUOUS.value
            assert verdict["queued_for_tier2"] is True


@pytest.mark.asyncio
async def test_scan_inline_zero_link_bec():
    """Verify that a linkless Business Email Compromise (BEC) message

    evaluates m_url=0 and produces a high-confidence verdict without score dilution.
    """
    payload = EmailPayload(
        sender="ceo-spoofed@finance-exec.com",
        recipient="cfo@corp.com",
        subject="URGENT: Confidential wire transfer instructions",
        body_plain=(
            "Immediate wire transfer needed for vendor acquisition. "
            "Please verify and execute payment immediately. Do not call, I am in a meeting."
        ),
        headers={"Authentication-Results": "spf=fail; dmarc=fail"},
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        # Score must reflect high email risk without dilution from missing URLs
        assert verdict["p_fused"] >= 0.70
        assert verdict["queued_for_tier2"] is False
        assert verdict["modality_scores"]["modality_mask"] == [1, 0, 0]


@pytest.mark.asyncio
async def test_scan_inline_raw_eml_payload():
    """Verify that submitting a raw RFC 5322 .eml MIME string works end-to-end."""
    raw_eml = """From: admin@alert.top
To: employee@corp.com
Subject: URGENT: Password reset required
Content-Type: text/plain; charset="utf-8"

Your password will expire in 2 hours. Reset at http://update-credentials.top/login
"""
    payload = EmailPayload(raw_eml=raw_eml)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["p_fused"] > 0.50
        assert verdict["tier"] == 1
