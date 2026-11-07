"""Calibrated late fusion and tri-state decision routing engine.

Assigned Subsystem Focus: Vraj Prajapati (C183).

Implements:
1. Modality presence mask M = [m_email, m_url, m_dom] where m_i in {0, 1}.
2. Calibrated Probabilistic-OR fusion component:
   P_OR = 1 - prod_{i in {email, url, dom}} (1 - m_i * w_i * P_i)
3. Stacking meta-classifier (optional learned weights):
   P_final = sigma(beta_0 + sum_i beta_i * (m_i * P_i) + gamma * P_OR)
4. Tri-state decision routing:
   P_final < P_PASS (0.35) -> VerdictStatus.PASS
   P_final > P_BLOCK (0.85) -> VerdictStatus.BLOCK
   P_PASS <= P_final <= P_BLOCK -> VerdictStatus.AMBIGUOUS (enqueues Tier 2 if URL present)
"""

import math

from core.config import settings
from core.schemas import ModalityScores, Verdict, VerdictStatus

DEFAULT_WEIGHTS: dict[str, float] = {
    "email": 1.0,
    "url": 1.0,
    "dom": 1.0,
}


def compute_probabilistic_or(
    scores: ModalityScores,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute the Probabilistic-OR combination over available modalities.

    Formula:
        P_OR = 1 - prod_{i in {email, url, dom}} (1 - m_i * w_i * P_i)

    Missing modalities (m_i = 0) yield factor (1 - 0) = 1, ensuring zero-link BEC
    messages (m_url = 0) or unreached pages (m_dom = 0) never dilute the score.

    Args:
        scores: ModalityScores containing p_email, p_url, p_dom and modality_mask.
        weights: Optional dictionary of modality reliability weights w_i in (0, 1].

    Returns:
        Float fused probability in [0.0, 1.0].
    """
    if scores is None:
        raise ValueError("scores parameter cannot be None")

    w = weights or DEFAULT_WEIGHTS
    w_email = float(w.get("email", 1.0))
    w_url = float(w.get("url", 1.0))
    w_dom = float(w.get("dom", 1.0))

    # Modality presences
    m_email = scores.m_email
    m_url = scores.m_url
    m_dom = scores.m_dom

    # If no modality is available
    if m_email == 0 and m_url == 0 and m_dom == 0:
        return 0.0

    # Extract probabilities, defaulting to 0.0 if None
    p_email = float(scores.p_email) if scores.p_email is not None else 0.0
    p_url = float(scores.p_url) if scores.p_url is not None else 0.0
    p_dom = float(scores.p_dom) if scores.p_dom is not None else 0.0

    # Probabilistic-OR factors: (1 - m_i * w_i * P_i)
    term_email = 1.0 - (m_email * w_email * p_email)
    term_url = 1.0 - (m_url * w_url * p_url)
    term_dom = 1.0 - (m_dom * w_dom * p_dom)

    # Clamp terms to [0.0, 1.0] for numerical safety
    term_email = max(0.0, min(1.0, term_email))
    term_url = max(0.0, min(1.0, term_url))
    term_dom = max(0.0, min(1.0, term_dom))

    product = term_email * term_url * term_dom
    p_or = 1.0 - product

    return float(max(0.0, min(1.0, round(p_or, 4))))


def _sigmoid(z: float) -> float:
    """Numerically stable sigmoid activation function."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        return ez / (1.0 + ez)


def fuse_modalities(
    scores: ModalityScores,
    weights: dict[str, float] | None = None,
    meta_coefficients: dict[str, float] | None = None,
    tier: int = 1,
) -> Verdict:
    """Evaluate multi-modal late fusion and generate a routing Verdict.

    Handles zero-link BEC messages (m_url=0) without diluting the score,
    and missing DOM evidence (m_dom=0) gracefully.

    Args:
        scores: Calibrated posterior probabilities and presence mask.
        weights: Reliability weights w_i.
        meta_coefficients: Stacking logistic regression weights:
            beta_0: Intercept
            beta_email, beta_url, beta_dom: Modality linear weights
            gamma: Weight for Probabilistic-OR term
        tier: Current evaluation tier (1 or 2).

    Returns:
        Verdict with tri-state status, final fused score, and routing flags.
    """
    if scores is None:
        raise ValueError("scores parameter cannot be None")

    p_or = compute_probabilistic_or(scores, weights=weights)

    if meta_coefficients:
        # Learned stacking logistic meta-classifier
        beta_0 = float(meta_coefficients.get("beta_0", 0.0))
        b_email = float(meta_coefficients.get("beta_email", 1.0))
        b_url = float(meta_coefficients.get("beta_url", 1.0))
        b_dom = float(meta_coefficients.get("beta_dom", 1.0))
        gamma = float(meta_coefficients.get("gamma", 1.0))

        p_e = scores.p_email if scores.p_email is not None else 0.0
        p_u = scores.p_url if scores.p_url is not None else 0.0
        p_d = scores.p_dom if scores.p_dom is not None else 0.0

        z = (
            beta_0
            + (b_email * scores.m_email * p_e)
            + (b_url * scores.m_url * p_u)
            + (b_dom * scores.m_dom * p_d)
            + (gamma * p_or)
        )
        p_final = float(round(_sigmoid(z), 4))
    else:
        # Default calibrated Probabilistic-OR
        p_final = p_or

    reasons: list[str] = []

    # Explain evidence contributions
    if scores.m_email == 1 and scores.p_email is not None:
        if scores.p_email >= 0.70:
            reasons.append(
                f"Suspicious email language / coercive intent detected (p_email={scores.p_email:.2f})"
            )
        elif scores.p_email <= 0.20:
            reasons.append(f"Benign message semantics (p_email={scores.p_email:.2f})")

    if scores.m_url == 1 and scores.p_url is not None:
        if scores.p_url >= 0.70:
            reasons.append(f"High-risk lexical URL indicators detected (p_url={scores.p_url:.2f})")
        elif scores.p_url <= 0.20:
            reasons.append(f"Benign URL lexical profile (p_url={scores.p_url:.2f})")

    if scores.m_dom == 1 and scores.p_dom is not None:
        if scores.p_dom >= 0.70:
            reasons.append(
                f"High-risk DOM structural indicators detected (p_dom={scores.p_dom:.2f})"
            )
        elif scores.p_dom <= 0.20:
            reasons.append(f"Benign webpage DOM structure (p_dom={scores.p_dom:.2f})")

    if (
        scores.m_url == 0
        and scores.m_email == 1
        and scores.p_email is not None
        and scores.p_email >= 0.70
    ):
        reasons.append(
            "Zero-link message with high phishing intent (Business Email Compromise profile)"
        )

    # Tri-state decision routing
    queued_for_tier2 = False

    if p_final > settings.P_BLOCK:
        status = VerdictStatus.BLOCK
        reasons.append(
            f"Fused risk score {p_final:.2f} exceeds block threshold ({settings.P_BLOCK:.2f})"
        )
    elif p_final < settings.P_PASS:
        status = VerdictStatus.PASS
        reasons.append(
            f"Fused risk score {p_final:.2f} is below pass threshold ({settings.P_PASS:.2f})"
        )
    else:
        # Ambiguous risk band [P_PASS, P_BLOCK]
        if tier == 1 and scores.m_url == 1:
            status = VerdictStatus.AMBIGUOUS
            queued_for_tier2 = True
            reasons.append(
                f"Score {p_final:.2f} in ambiguous band [{settings.P_PASS:.2f}, {settings.P_BLOCK:.2f}]; queued for Tier-2 DOM sandbox"
            )
        else:
            status = VerdictStatus.FLAG
            reasons.append(f"Score {p_final:.2f} flagged as suspicious")

    return Verdict(
        status=status,
        p_fused=p_final,
        reasons=reasons,
        tier=tier,
        queued_for_tier2=queued_for_tier2,
        modality_scores=scores,
    )
