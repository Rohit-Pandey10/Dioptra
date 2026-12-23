"""Tests verifying that every service module is independently importable and defined properly."""

import pytest

from core.schemas import ModalityScores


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

    parsed = parse_mime_email(b"Subject: Test\n\nBody")
    assert parsed.subject == "Test"

    urls = extract_urls("Click here: http://example.com")
    assert urls == ["http://example.com"]

    auth = extract_authentication_results({})
    assert auth.spf == "none"

    assert verify_spf("1.2.3.4", "example.com") in ("none", "pass", "fail")
    assert verify_dkim(b"test") in ("none", "pass", "fail")
    assert verify_dmarc("example.com", "pass", "pass")["status"] == "pass"


def test_import_tier1_models():
    from services.tier1_models.meta_fusion import compute_probabilistic_or, fuse_modalities
    from services.tier1_models.text_engine import DistilBertTextEngine
    from services.tier1_models.url_engine import LexicalURLEngine

    url_engine = LexicalURLEngine()
    assert len(url_engine.FEATURE_NAMES) >= 15
    assert url_engine.is_loaded
    p_example = url_engine.predict_proba("http://example.com")
    assert p_example is not None and 0.0 <= p_example <= 1.0

    text_engine = DistilBertTextEngine()
    with pytest.raises(NotImplementedError):
        text_engine.predict_proba("hello")

    # Meta-fusion is implemented for real in Phase 3
    scores = ModalityScores(p_email=0.5, p_url=0.5)
    p_or = compute_probabilistic_or(scores)
    assert 0.0 <= p_or <= 1.0

    verdict = fuse_modalities(scores)
    assert verdict.p_fused == p_or


def test_import_tier2_sandbox():
    from services.tier2_sandbox.celery_app import celery_app, investigate_url_task
    from services.tier2_sandbox.dom_scorer import DOMScorer
    from services.tier2_sandbox.playwright_worker import is_ssrf_safe, run_sandbox_investigation

    assert celery_app is not None
    assert investigate_url_task is not None
    assert run_sandbox_investigation is not None

    scorer = DOMScorer()
    assert scorer.score_dom({}) == 0.0

    # SSRF guard is fully implemented
    assert not is_ssrf_safe("http://127.0.0.1")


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
    assert hop.parse_hops([]) == []

    clusterer = CampaignGraphClusterer()
    assert clusterer.get_all_clusters() == []
