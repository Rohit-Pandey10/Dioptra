"""Tests for the gateway Tier-2 sandbox callback endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient

from core.schemas import SandboxResult, VerdictStatus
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
        assert len(data["reasons"]) > 0


@pytest.mark.asyncio
async def test_sandbox_callback_unreachable():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sandbox_result = SandboxResult(
            url="http://offline-domain.invalid",
            reachable=False,
            m_dom=0,
            error_message="DNS resolution failed",
        )

        response = await client.post(
            "/api/v1/sandbox/callback",
            json=sandbox_result.model_dump(),
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == VerdictStatus.FLAG.value
        assert data["tier"] == 2
        assert "unreachable" in data["reasons"][0].lower()
