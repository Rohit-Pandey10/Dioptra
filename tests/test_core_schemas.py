"""Unit tests for Pydantic v2 core data schemas and validation contracts."""

import pytest
from pydantic import ValidationError

from core.schemas import (
    AuthResult,
    EmailPayload,
    ForensicReport,
    ModalityScores,
    ParsedEmail,
    SandboxResult,
    Verdict,
    VerdictStatus,
    XAIExplanation,
)


def test_email_payload_schema():
    payload = EmailPayload(
        sender="spoofed@bank.com",
        recipient="victim@corp.com",
        subject="Account Suspended",
        body_plain="Click here to reactivate.",
    )
    assert payload.sender == "spoofed@bank.com"
    assert payload.headers == {}
    data = payload.model_dump()
    assert data["subject"] == "Account Suspended"


def test_auth_result_schema():
    auth = AuthResult(
        spf="fail",
        dkim="none",
        dmarc="fail",
        spf_domain="bank.com",
        dmarc_aligned=False,
    )
    assert auth.spf == "fail"
    assert not auth.dmarc_aligned


def test_parsed_email_schema():
    parsed = ParsedEmail(
        sender="hr@legit.com",
        recipient="all@legit.com",
        subject="Payroll Update",
        body_plain="Link below",
        extracted_urls=["https://phish.top/login"],
        received_headers=["from external.host (203.0.113.10)"],
    )
    assert len(parsed.extracted_urls) == 1
    assert parsed.extracted_urls[0] == "https://phish.top/login"
    assert parsed.auth.spf == "none"


def test_modality_scores_auto_mask():
    # Full presence
    scores_full = ModalityScores(p_email=0.8, p_url=0.9, p_dom=0.7)
    assert scores_full.modality_mask == [1, 1, 1]
    assert scores_full.m_email == 1
    assert scores_full.m_url == 1
    assert scores_full.m_dom == 1

    # Missing URL and DOM (e.g. zero-link BEC)
    scores_bec = ModalityScores(p_email=0.85, p_url=None, p_dom=None)
    assert scores_bec.modality_mask == [1, 0, 0]
    assert scores_bec.m_email == 1
    assert scores_bec.m_url == 0
    assert scores_bec.m_dom == 0

    # Missing DOM only (Tier 1 completed, Tier 2 pending)
    scores_tier1 = ModalityScores(p_email=0.4, p_url=0.6, p_dom=None)
    assert scores_tier1.modality_mask == [1, 1, 0]
    assert scores_tier1.m_dom == 0


def test_modality_scores_bounds():
    with pytest.raises(ValidationError):
        ModalityScores(p_email=1.5, p_url=0.5, p_dom=0.5)

    with pytest.raises(ValidationError):
        ModalityScores(p_email=-0.1, p_url=0.5, p_dom=0.5)


def test_modality_scores_mask_mismatch_rejected():
    with pytest.raises(ValidationError):
        ModalityScores(p_email=None, modality_mask=[1, 0, 0])

    with pytest.raises(ValidationError):
        ModalityScores(p_email=0.8, modality_mask=[0, 0, 0])

    with pytest.raises(ValidationError):
        ModalityScores(p_email=0.8, p_url=0.5, modality_mask=[1, 0, 0])

    with pytest.raises(ValidationError):
        ModalityScores(modality_mask=[1, 2, 0])


def test_sandbox_result_schema_unreachable():
    # Unreachable URL contract: must return m_dom=0 and not raise
    result = SandboxResult(
        url="http://dead-host.invalid",
        reachable=False,
        m_dom=0,
        error_message="DNS resolution failed",
    )
    assert not result.reachable
    assert result.m_dom == 0
    assert result.has_password_input is False
    assert result.p_dom is None


def test_sandbox_result_schema_reachable():
    result = SandboxResult(
        url="http://phish-login.example.com",
        final_url="http://phish-login.example.com/login.php",
        status_code=200,
        reachable=True,
        has_password_input=True,
        external_form_actions=["https://dropzone.attacker.net/harvest"],
        anchor_domain_mismatches=[{"text_domain": "paypal.com", "href_domain": "attacker.net"}],
        p_dom=0.94,
        m_dom=1,
    )
    assert result.reachable
    assert result.m_dom == 1
    assert result.has_password_input
    assert len(result.external_form_actions) == 1


def test_xai_explanation_schema():
    xai = XAIExplanation(
        summary="High probability phishing detected via credential harvesting signals.",
        tabular_shap_values={"homoglyph_count": 0.35, "char_entropy": 0.22},
        top_risk_factors=["Punycode homoglyph detected", "External password submission form"],
        banner_message="WARNING: This message links to a lookalike domain.",
    )
    assert "homoglyph_count" in xai.tabular_shap_values
    assert len(xai.top_risk_factors) == 2


def test_forensic_report_schema():
    report = ForensicReport(
        originating_ip="198.51.100.25",
        hops=[{"hop": 1, "ip": "198.51.100.25", "by": "mx.corp.com"}],
        geoip={"country": "RO", "asn": 12345, "isp": "Bulletproof Host"},
        campaign_cluster_id="cluster-042",
        related_campaign_urls=["http://phish1.com", "http://phish2.com"],
    )
    assert report.originating_ip == "198.51.100.25"
    assert report.campaign_cluster_id == "cluster-042"


def test_verdict_schema():
    verdict = Verdict(
        status=VerdictStatus.BLOCK,
        p_fused=0.92,
        reasons=["High lexical URL risk", "SPF authentication failure"],
        tier=1,
        queued_for_tier2=False,
    )
    assert verdict.status == VerdictStatus.BLOCK
    assert verdict.p_fused == 0.92
    assert not verdict.queued_for_tier2
