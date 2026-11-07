"""Tests verifying that every service module is independently importable and stubs adhere to contracts."""

import pytest


def test_import_gateway():
    from services.gateway.app import app, create_app
    from services.gateway.router import router

    assert app is not None
    assert create_app is not None
    assert router is not None


def test_import_parser():
    from services.parser.header_auth import (
        extract_authentication_results,
        verify_dkim,
        verify_dmarc,
        verify_spf,
    )
    from services.parser.mime_parser import extract_urls, parse_mime_email

    with pytest.raises(NotImplementedError):
        parse_mime_email(b"Subject: Test\n\nBody")

    with pytest.raises(NotImplementedError):
        extract_urls("Click here: http://example.com")

    with pytest.raises(NotImplementedError):
        extract_authentication_results({})

    with pytest.raises(NotImplementedError):
        verify_spf("1.2.3.4", "example.com")

    with pytest.raises(NotImplementedError):
        verify_dkim(b"test")

    with pytest.raises(NotImplementedError):
        verify_dmarc("example.com", "pass", "pass")


def test_import_tier1_models():
    from services.tier1_models.meta_fusion import compute_probabilistic_or, fuse_modalities
    from services.tier1_models.text_engine import DistilBertTextEngine
    from services.tier1_models.url_engine import LexicalURLEngine

    url_engine = LexicalURLEngine()
    assert len(url_engine.FEATURE_NAMES) == 15
    with pytest.raises(NotImplementedError):
        url_engine.predict_proba("http://example.com")

    text_engine = DistilBertTextEngine()
    with pytest.raises(NotImplementedError):
        text_engine.predict_proba("hello")

    with pytest.raises(NotImplementedError):
        compute_probabilistic_or(None)  # type: ignore

    with pytest.raises(NotImplementedError):
        fuse_modalities(None)  # type: ignore


def test_import_tier2_sandbox():
    from services.tier2_sandbox.celery_app import celery_app, investigate_url_task
    from services.tier2_sandbox.dom_scorer import DOMScorer
    from services.tier2_sandbox.playwright_worker import is_ssrf_safe

    assert celery_app is not None
    scorer = DOMScorer()
    with pytest.raises(NotImplementedError):
        scorer.score_dom({})

    with pytest.raises(NotImplementedError):
        is_ssrf_safe("http://127.0.0.1")

    with pytest.raises(NotImplementedError):
        investigate_url_task("http://example.com")


def test_import_xai():
    from core.schemas import Verdict, VerdictStatus
    from services.xai.template_formatter import format_soc_narrative, format_user_warning_banner
    from services.xai.treeshap_engine import TreeSHAPEngine

    xai_engine = TreeSHAPEngine()
    with pytest.raises(NotImplementedError):
        xai_engine.explain_url_features({})

    dummy_verdict = Verdict(status=VerdictStatus.PASS, p_fused=0.1)
    with pytest.raises(NotImplementedError):
        format_user_warning_banner(dummy_verdict)

    with pytest.raises(NotImplementedError):
        format_soc_narrative(dummy_verdict)


def test_import_forensics():
    from services.forensics.graph_clustering import CampaignGraphClusterer
    from services.forensics.hop_analyzer import HopAnalyzer

    hop = HopAnalyzer()
    with pytest.raises(NotImplementedError):
        hop.parse_hops([])

    clusterer = CampaignGraphClusterer()
    with pytest.raises(NotImplementedError):
        clusterer.get_all_clusters()
