"""Shared pytest fixtures for Dioptra tests."""

import os

# Keep OpenMP single-threaded before LightGBM/ONNX Runtime import on macOS arm64.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest

from core.schemas import EmailPayload, ModalityScores, ParsedEmail


@pytest.fixture
def sample_email_payload() -> EmailPayload:
    return EmailPayload(
        message_id="<test-001@example.com>",
        sender="security@service-notification.com",
        recipient="user@example.com",
        subject="URGENT: Password expired",
        body_plain="Please update your password immediately at http://login-update-security.com",
    )


@pytest.fixture
def sample_parsed_email() -> ParsedEmail:
    return ParsedEmail(
        message_id="<test-001@example.com>",
        sender="security@service-notification.com",
        recipient="user@example.com",
        subject="URGENT: Password expired",
        body_plain="Please update your password immediately at http://login-update-security.com",
        extracted_urls=["http://login-update-security.com"],
        received_headers=[
            "from mail.attacker.org (mail.attacker.org [198.51.100.1]) by mx.example.com",
            "from internal.hop (10.0.0.5) by mail.attacker.org",
        ],
    )


@pytest.fixture
def full_modality_scores() -> ModalityScores:
    return ModalityScores(
        p_email=0.88,
        p_url=0.92,
        p_dom=0.95,
        modality_mask=[1, 1, 1],
    )


@pytest.fixture
def bec_modality_scores() -> ModalityScores:
    """Zero-link Business Email Compromise: m_url=0, m_dom=0."""
    return ModalityScores(
        p_email=0.78,
        p_url=None,
        p_dom=None,
    )
