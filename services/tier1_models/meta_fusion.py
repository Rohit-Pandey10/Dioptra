"""Calibrated late fusion and tri-state decision routing engine.

Assigned Subsystem Focus: Vraj Prajapati (C183).

Implements:
1. Modality presence mask M = [m_email, m_url, m_dom] where m_i in {0, 1}.
2. Calibrated Probabilistic-OR fusion component:
   P_OR = 1 - prod_{i in {email, url, dom}} (1 - m_i * w_i * P_i)
3. Stacking meta-classifier (optional learned weights over [P*M, M, P_OR]):
   P_final = sigma(beta_0 + sum_i beta_i * (m_i * P_i) + sum_i beta_m_i * m_i + gamma * P_OR)
4. Tri-state decision routing (plus separate no_evidence outcome when M = [0, 0, 0]):
   M == [0, 0, 0] -> VerdictStatus.NO_EVIDENCE (p_fused=None, never routed to PASS)
   P_final < P_PASS (0.35) -> VerdictStatus.PASS
   P_final > P_BLOCK (0.85) -> VerdictStatus.BLOCK
   P_PASS <= P_final <= P_BLOCK -> VerdictStatus.AMBIGUOUS (enqueues Tier 2 if URL present)
"""

import json
import math
from pathlib import Path
from typing import Any

from core.config import settings
from core.schemas import ModalityScores, Verdict, VerdictStatus

DEFAULT_WEIGHTS: dict[str, float] = {
    "email": 1.0,
    "url": 1.0,
    "dom": 1.0,
}

STACKER_COEF_KEYS: tuple[str, ...] = (
    "beta_0",
    "beta_email",
    "beta_url",
    "beta_dom",
    "beta_m_email",
    "beta_m_url",
    "beta_m_dom",
    "gamma",
)


def _validate_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Validate that every reliability weight w_i lies strictly in (0, 1]."""
    if weights is None:
        return DEFAULT_WEIGHTS

    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"Unknown modality weight keys: {sorted(unknown)}")

    validated: dict[str, float] = {}
    for key, default_val in DEFAULT_WEIGHTS.items():
        val = float(weights.get(key, default_val))
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"Weight for '{key}' must be in (0, 1], got {val}")
        validated[key] = val
    return validated


def _extract_present_modalities(scores: ModalityScores) -> list[tuple[str, float]]:
    """Validate score/mask consistency and return (modality_name, prob) for present channels."""
    present: list[tuple[str, float]] = []
    for name, prob, flag in (
        ("email", scores.p_email, scores.m_email),
        ("url", scores.p_url, scores.m_url),
        ("dom", scores.p_dom, scores.m_dom),
    ):
        if flag not in (0, 1):
            raise ValueError(f"Modality mask flag for '{name}' must be 0 or 1, got {flag}")
        if flag == 1:
            if prob is None:
                raise ValueError(f"p_{name} cannot be None when m_{name} == 1")
            present.append((name, float(prob)))
        elif prob is not None:
            raise ValueError(f"p_{name} is provided ({prob}) when m_{name} == 0")
    return present


def compute_probabilistic_or(
    scores: ModalityScores,
    weights: dict[str, float] | None = None,
) -> float | None:
    """Compute the Probabilistic-OR combination over available modalities.

    Formula:
        P_OR = 1 - prod_{i in {email, url, dom}} (1 - m_i * w_i * P_i)

    Missing modalities (m_i = 0) yield factor (1 - 0) = 1, ensuring zero-link BEC
    messages (m_url = 0) or unreached pages (m_dom = 0) never dilute the score.
    Returns None when no modality is present (M = [0, 0, 0]).

    Args:
        scores: ModalityScores containing p_email, p_url, p_dom and modality_mask.
        weights: Optional dictionary of modality reliability weights w_i in (0, 1].

    Returns:
        Unrounded float fused probability in [0.0, 1.0], or None if no evidence exists.
    """
    if scores is None:
        raise ValueError("scores parameter cannot be None")

    w = _validate_weights(weights)
    present = _extract_present_modalities(scores)

    if not present:
        return None

    if len(present) == 1:
        name, prob = present[0]
        p_or = w[name] * prob
    else:
        product = math.prod(1.0 - (w[name] * prob) for name, prob in present)
        p_or = 1.0 - product

    return float(max(0.0, min(1.0, p_or)))


def _sigmoid(z: float) -> float:
    """Numerically stable sigmoid activation function."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def calibrate_scores(
    scores: ModalityScores,
    calibrators: dict[str, dict[str, float] | None] | None,
) -> ModalityScores:
    """Apply per-channel Platt scaling to present modalities only.

    Missing modalities (m_i == 0) remain None so presence semantics are preserved.
    A channel mapped to None uses identity calibration (p -> p).
    """
    if not calibrators:
        return scores

    _extract_present_modalities(scores)

    def _cal(name: str, prob: float | None, flag: int) -> float | None:
        if flag == 0 or prob is None:
            return None
        params = calibrators.get(name)
        if not params:
            return float(prob)
        coef = float(params["coef"])
        intercept = float(params["intercept"])
        return float(max(0.0, min(1.0, _sigmoid((coef * float(prob)) + intercept))))

    return ModalityScores(
        p_email=_cal("email", scores.p_email, scores.m_email),
        p_url=_cal("url", scores.p_url, scores.m_url),
        p_dom=_cal("dom", scores.p_dom, scores.m_dom),
        modality_mask=list(scores.modality_mask),
    )


def load_meta_fusion_artifact(
    path: str | Path,
    *,
    allow_simulated: bool = False,
) -> dict[str, Any]:
    """Load and validate a JSON meta-fusion artifact exported by fusion_harness.

    Refuses artifacts stamped with data_label == 'SIMULATED' unless allow_simulated=True
    so verification weights cannot be loaded into production accidentally.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Meta-fusion artifact must be a JSON object")

    data_label = str(raw.get("data_label", "")).upper()
    if data_label == "SIMULATED" and not allow_simulated:
        raise ValueError("Refusing to load SIMULATED meta-fusion artifact in production mode")

    weights = _validate_weights(raw.get("weights"))

    calibrators_raw = raw.get("calibrators") or {}
    if not isinstance(calibrators_raw, dict):
        raise ValueError("Artifact 'calibrators' must be a dict")
    calibrators: dict[str, dict[str, float] | None] = {}
    for ch in DEFAULT_WEIGHTS:
        entry = calibrators_raw.get(ch)
        if entry is None:
            calibrators[ch] = None
        else:
            if not isinstance(entry, dict) or "coef" not in entry or "intercept" not in entry:
                raise ValueError(f"Calibrator for '{ch}' must have 'coef' and 'intercept'")
            coef = float(entry["coef"])
            intercept = float(entry["intercept"])
            if not (math.isfinite(coef) and math.isfinite(intercept)):
                raise ValueError(f"Calibrator for '{ch}' must have finite parameters")
            calibrators[ch] = {"coef": coef, "intercept": intercept}

    meta_raw = raw.get("meta_coefficients")
    meta_coefficients: dict[str, float] | None = None
    if meta_raw is not None:
        if not isinstance(meta_raw, dict):
            raise ValueError("Artifact 'meta_coefficients' must be a dict")
        missing = [k for k in STACKER_COEF_KEYS if k not in meta_raw]
        if missing:
            raise ValueError(f"Artifact 'meta_coefficients' missing keys: {missing}")
        meta_coefficients = {}
        for k in STACKER_COEF_KEYS:
            val = float(meta_raw[k])
            if not math.isfinite(val):
                raise ValueError(f"meta_coefficients['{k}'] must be finite, got {val}")
            meta_coefficients[k] = val

    return {
        "data_label": data_label or "UNKNOWN",
        "calibrators": calibrators,
        "weights": weights,
        "meta_coefficients": meta_coefficients,
    }


def fuse_modalities(
    scores: ModalityScores,
    weights: dict[str, float] | None = None,
    meta_coefficients: dict[str, float] | None = None,
    tier: int = 1,
    calibrators: dict[str, dict[str, float] | None] | None = None,
) -> Verdict:
    """Evaluate multi-modal late fusion and generate a routing Verdict.

    Handles zero-link BEC messages (m_url=0) without diluting the score,
    missing DOM evidence (m_dom=0) gracefully, and all-missing rows ([0, 0, 0])
    as VerdictStatus.NO_EVIDENCE (never PASS).

    Args:
        scores: Posterior probabilities and presence mask.
        weights: Reliability weights w_i in (0, 1].
        meta_coefficients: Stacking logistic regression weights over [P*M, M, P_OR]:
            beta_0: Intercept
            beta_email, beta_url, beta_dom: Modality linear weights on (m_i * P_i)
            beta_m_email, beta_m_url, beta_m_dom: Raw presence mask weights on m_i
            gamma: Weight for Probabilistic-OR term
        tier: Current evaluation tier (1 or 2).
        calibrators: Optional per-channel Platt scaling params {'email': {'coef', 'intercept'}, ...}.

    Returns:
        Verdict with routing status, final fused score, and routing flags.
    """
    if scores is None:
        raise ValueError("scores parameter cannot be None")

    effective_scores = calibrate_scores(scores, calibrators) if calibrators else scores
    p_or = compute_probabilistic_or(effective_scores, weights=weights)

    if p_or is None:
        return Verdict(
            status=VerdictStatus.NO_EVIDENCE,
            p_fused=None,
            reasons=["No modality evidence available (all modality masks are 0)"],
            tier=tier,
            queued_for_tier2=False,
            modality_scores=effective_scores,
        )

    if meta_coefficients:
        # Learned stacking logistic meta-classifier over [P*M, M, P_OR]
        beta_0 = float(meta_coefficients.get("beta_0", 0.0))
        b_email = float(meta_coefficients.get("beta_email", 1.0))
        b_url = float(meta_coefficients.get("beta_url", 1.0))
        b_dom = float(meta_coefficients.get("beta_dom", 1.0))
        b_m_email = float(meta_coefficients.get("beta_m_email", 0.0))
        b_m_url = float(meta_coefficients.get("beta_m_url", 0.0))
        b_m_dom = float(meta_coefficients.get("beta_m_dom", 0.0))
        gamma = float(meta_coefficients.get("gamma", 1.0))

        p_e = effective_scores.p_email if effective_scores.p_email is not None else 0.0
        p_u = effective_scores.p_url if effective_scores.p_url is not None else 0.0
        p_d = effective_scores.p_dom if effective_scores.p_dom is not None else 0.0

        z = (
            beta_0
            + (b_email * effective_scores.m_email * p_e)
            + (b_url * effective_scores.m_url * p_u)
            + (b_dom * effective_scores.m_dom * p_d)
            + (b_m_email * effective_scores.m_email)
            + (b_m_url * effective_scores.m_url)
            + (b_m_dom * effective_scores.m_dom)
            + (gamma * p_or)
        )
        p_final = float(max(0.0, min(1.0, _sigmoid(z))))
    else:
        # Default calibrated Probabilistic-OR
        p_final = p_or

    reasons: list[str] = []

    # Explain evidence contributions
    if effective_scores.m_email == 1 and effective_scores.p_email is not None:
        if effective_scores.p_email >= 0.70:
            reasons.append(
                f"Suspicious email language / coercive intent detected (p_email={effective_scores.p_email:.2f})"
            )
        elif effective_scores.p_email <= 0.20:
            reasons.append(f"Benign message semantics (p_email={effective_scores.p_email:.2f})")

    if effective_scores.m_url == 1 and effective_scores.p_url is not None:
        if effective_scores.p_url >= 0.70:
            reasons.append(
                f"High-risk lexical URL indicators detected (p_url={effective_scores.p_url:.2f})"
            )
        elif effective_scores.p_url <= 0.20:
            reasons.append(f"Benign URL lexical profile (p_url={effective_scores.p_url:.2f})")

    if effective_scores.m_dom == 1 and effective_scores.p_dom is not None:
        if effective_scores.p_dom >= 0.70:
            reasons.append(
                f"High-risk DOM structural indicators detected (p_dom={effective_scores.p_dom:.2f})"
            )
        elif effective_scores.p_dom <= 0.20:
            reasons.append(f"Benign webpage DOM structure (p_dom={effective_scores.p_dom:.2f})")

    if (
        effective_scores.m_url == 0
        and effective_scores.m_email == 1
        and effective_scores.p_email is not None
        and effective_scores.p_email >= 0.70
    ):
        reasons.append(
            "Zero-link message with high phishing intent (Business Email Compromise profile)"
        )

    # Tri-state decision routing using unrounded p_final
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
        if tier == 1 and effective_scores.m_url == 1:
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
        modality_scores=effective_scores,
    )
