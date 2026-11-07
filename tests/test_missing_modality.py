"""Tests for missing modality resilience (zero-link BEC, unreachable URLs, offline DOM)."""

from core.schemas import ModalityScores, VerdictStatus
from services.tier1_models.meta_fusion import compute_probabilistic_or, fuse_modalities


def test_zero_link_bec_modality_mask():
    """Verify that a linkless Business Email Compromise email creates a valid mask [1, 0, 0]."""
    scores = ModalityScores(p_email=0.82, p_url=None, p_dom=None)
    assert scores.modality_mask == [1, 0, 0]
    assert scores.m_email == 1
    assert scores.m_url == 0
    assert scores.m_dom == 0


def test_unreachable_dom_modality_mask():
    """Verify that when a URL fails to load in Tier 2, m_dom remains 0."""
    scores = ModalityScores(p_email=0.65, p_url=0.70, p_dom=None, modality_mask=[1, 1, 0])
    assert scores.modality_mask == [1, 1, 0]
    assert scores.m_email == 1
    assert scores.m_url == 1
    assert scores.m_dom == 0


def test_zero_link_bec_does_not_dilute_score():
    """Critical property: a zero-link email with high phishing intent (m_url=0)

    must NOT have its risk score diluted by missing modalities.
    """
    scores = ModalityScores(p_email=0.88, p_url=None, p_dom=None)

    # Probabilistic-OR must equal p_email exactly
    p_or = compute_probabilistic_or(scores)
    assert p_or == 0.88

    verdict = fuse_modalities(scores, tier=1)
    assert verdict.status == VerdictStatus.BLOCK
    assert verdict.p_fused == 0.88
    assert not verdict.queued_for_tier2
    assert any("zero-link" in r.lower() or "compromise" in r.lower() for r in verdict.reasons)


def test_zero_link_bec_moderate_intent():
    """A zero-link email with moderate score (e.g. 0.55) falls in the ambiguous band,

    but since m_url=0, it cannot be queued for browser sandboxing and must be flagged.
    """
    scores = ModalityScores(p_email=0.55, p_url=None, p_dom=None)
    verdict = fuse_modalities(scores, tier=1)

    assert verdict.status == VerdictStatus.FLAG
    assert verdict.p_fused == 0.55
    assert not verdict.queued_for_tier2


def test_missing_dom_ambiguous_band_enqueues_tier2():
    """Tier 1 with border text (0.50) and border URL (0.50) yields P_OR = 0.75,

    which lies in [0.35, 0.85] and must enqueue Tier 2.
    """
    scores = ModalityScores(p_email=0.50, p_url=0.50, p_dom=None)
    p_or = compute_probabilistic_or(scores)
    # 1 - (1 - 0.5)*(1 - 0.5) = 1 - 0.25 = 0.75
    assert p_or == 0.75

    verdict = fuse_modalities(scores, tier=1)
    assert verdict.status == VerdictStatus.AMBIGUOUS
    assert verdict.queued_for_tier2 is True
    assert verdict.p_fused == 0.75


def test_missing_dom_tier2_completion():
    """When tier=2 is evaluated with m_dom=0 (e.g. unreachable webpage),

    the ambiguous band must FLAG rather than re-enqueuing Tier 2.
    """
    scores = ModalityScores(p_email=0.50, p_url=0.50, p_dom=None, modality_mask=[1, 1, 0])
    verdict = fuse_modalities(scores, tier=2)

    assert verdict.status == VerdictStatus.FLAG
    assert verdict.queued_for_tier2 is False
    assert verdict.tier == 2
