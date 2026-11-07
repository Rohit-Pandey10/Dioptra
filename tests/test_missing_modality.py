"""Tests for missing modality resilience (zero-link BEC, unreachable URLs, offline DOM)."""

import pytest

from core.schemas import ModalityScores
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


@pytest.mark.xfail(
    raises=NotImplementedError, reason="Phase 1 stub: meta_fusion implemented in Phase 3"
)
def test_probabilistic_or_zero_link_stub():
    scores = ModalityScores(p_email=0.82, p_url=None, p_dom=None)
    compute_probabilistic_or(scores)


@pytest.mark.xfail(
    raises=NotImplementedError, reason="Phase 1 stub: meta_fusion implemented in Phase 3"
)
def test_fuse_modalities_stub():
    scores = ModalityScores(p_email=0.82, p_url=None, p_dom=None)
    fuse_modalities(scores)
