"""Phase 4 fusion evaluation harness for Dioptra.

Base method: Ismail et al., arXiv:2606.21690 (calibrated probabilistic-OR).

Design guarantees:
- Inputs must already be aligned per sample (sample_id, campaign_id, label,
  p_email, m_email, p_url, m_url, p_dom, m_dom). Unrelated datasets are never
  silently joined.
- Outer CV splits strictly by campaign_id using StratifiedGroupKFold (zero campaign
  overlap while preserving phishing class balance across folds).
- Inside each outer training fold, per-channel calibrators and the stacked
  logistic regression are NEVER fit on the same predictions: an inner
  StratifiedGroupKFold split by campaign_id produces strictly out-of-fold
  calibrated channel scores for fitting the stacker.
- Noisy-OR weights are fixed at 1.0 (never tuned on test data).
- The ~5% phishing prevalence scenario is applied to test folds only.
- Rows with no modality present (m_email + m_url + m_dom == 0) are classified
  as "no_evidence" and counted separately — never as "pass".
- Simulated verification data is explicitly labeled SIMULATED in every output.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from core.config import settings

CHANNELS: tuple[str, ...] = ("email", "url", "dom")
PROB_COLS: tuple[str, ...] = ("p_email", "p_url", "p_dom")
MASK_COLS: tuple[str, ...] = ("m_email", "m_url", "m_dom")
REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "campaign_id",
    "label",
    "p_email",
    "m_email",
    "p_url",
    "m_url",
    "p_dom",
    "m_dom",
)
SCENARIOS: tuple[str, ...] = (
    "all_modalities",
    "drop_email",
    "drop_url",
    "drop_dom",
    "prevalence_5pct",
)
METHODS: tuple[str, ...] = ("weighted_average", "noisy_or", "stacker")
NOISY_OR_WEIGHT: float = 1.0  # Fixed; never tuned on test data.
DATA_LABEL_SIMULATED: str = "SIMULATED"
DEFAULT_DECISION_THRESHOLD: float = 0.50


def _mask_probs(P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Replace absent or NaN modality probabilities with 0.0 for masked arithmetic."""
    P_arr = np.asarray(P, dtype=float)
    M_arr = np.asarray(M, dtype=int)
    safe = np.where((M_arr == 1) & np.isfinite(P_arr), P_arr, 0.0)
    return np.clip(safe, 0.0, 1.0)


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate aligned per-sample evaluation input schema."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["sample_id"].isna().any() or df["sample_id"].duplicated().any():
        raise ValueError("sample_id must be non-null and unique (no silent joins or duplicates).")

    if df["campaign_id"].isna().any():
        raise ValueError("campaign_id must be non-null for every sample.")

    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("label must contain only binary values 0 or 1.")

    for p_col, m_col in zip(PROB_COLS, MASK_COLS, strict=True):
        m_vals = pd.to_numeric(df[m_col], errors="coerce")
        if m_vals.isna().any() or not set(m_vals.unique()).issubset({0, 1}):
            raise ValueError(f"{m_col} must contain only binary values 0 or 1.")

        present = m_vals == 1
        if present.any():
            p_vals = pd.to_numeric(df.loc[present, p_col], errors="coerce")
            if p_vals.isna().any() or not np.isfinite(p_vals.to_numpy()).all():
                raise ValueError(f"{p_col} must be finite when {m_col} == 1.")
            if ((p_vals < 0.0) | (p_vals > 1.0)).any():
                raise ValueError(f"{p_col} must lie in [0.0, 1.0] when {m_col} == 1.")


def extract_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (P, M, y, groups) numpy arrays from a validated DataFrame."""
    validate_dataset(df)
    P = df[list(PROB_COLS)].to_numpy(dtype=float)
    M = df[list(MASK_COLS)].to_numpy(dtype=int)
    y = df["label"].to_numpy(dtype=int)
    groups = df["campaign_id"].astype(str).to_numpy()
    return P, M, y, groups


def weighted_average(P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Equal-weight average over present modalities; NaN for no-evidence rows."""
    P_arr = np.asarray(P, dtype=float)
    M_arr = np.asarray(M, dtype=int)
    counts = M_arr.sum(axis=1)
    P_masked = _mask_probs(P_arr, M_arr)
    scores = np.full(P_arr.shape[0], np.nan, dtype=float)
    has_ev = counts > 0
    scores[has_ev] = P_masked[has_ev].sum(axis=1) / counts[has_ev]
    return scores


def noisy_or(P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Probabilistic-OR with weights fixed at 1.0; NaN for no-evidence rows.

    Formula: P_OR = 1 - prod_i (1 - m_i * 1.0 * P_i) for rows with sum(M) > 0.
    """
    P_arr = np.asarray(P, dtype=float)
    M_arr = np.asarray(M, dtype=int)
    counts = M_arr.sum(axis=1)
    P_masked = _mask_probs(P_arr, M_arr)
    scores = np.full(P_arr.shape[0], np.nan, dtype=float)
    has_ev = counts > 0
    scores[has_ev] = 1.0 - np.prod(1.0 - NOISY_OR_WEIGHT * P_masked[has_ev], axis=1)
    return np.clip(scores, 0.0, 1.0) if has_ev.any() else scores


def build_stacker_features(P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Build stacker feature matrix [P*M, M, noisy_or] for rows with evidence."""
    P_arr = np.asarray(P, dtype=float)
    M_arr = np.asarray(M, dtype=int)
    P_masked = _mask_probs(P_arr, M_arr)
    p_or = noisy_or(P_arr, M_arr)
    p_or_safe = np.where(np.isfinite(p_or), p_or, 0.0)
    return np.column_stack([P_masked, M_arr.astype(float), p_or_safe])


@dataclass
class ChannelCalibrator:
    """Per-channel Platt scaling calibrator fit strictly on present training rows."""

    channel_index: int
    model: LogisticRegression | None = None
    used_identity_fallback: bool = False

    def fit(self, P: np.ndarray, M: np.ndarray, y: np.ndarray) -> ChannelCalibrator:
        present = (M[:, self.channel_index] == 1) & np.isfinite(P[:, self.channel_index])
        if present.sum() < 2 or len(np.unique(y[present])) < 2:
            self.model = None
            self.used_identity_fallback = True
            return self

        x = np.clip(P[present, self.channel_index], 0.0, 1.0).reshape(-1, 1)
        lr = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)
        lr.fit(x, y[present])
        self.model = lr
        self.used_identity_fallback = False
        return self

    def transform(self, P: np.ndarray, M: np.ndarray) -> np.ndarray:
        out = np.full(P.shape[0], np.nan, dtype=float)
        present = (M[:, self.channel_index] == 1) & np.isfinite(P[:, self.channel_index])
        if not present.any():
            return out

        x = np.clip(P[present, self.channel_index], 0.0, 1.0)
        if self.model is None:
            out[present] = x
        else:
            out[present] = np.clip(self.model.predict_proba(x.reshape(-1, 1))[:, 1], 0.0, 1.0)
        return out


def _fit_channel_calibrators(
    P: np.ndarray, M: np.ndarray, y: np.ndarray
) -> list[ChannelCalibrator]:
    return [ChannelCalibrator(i).fit(P, M, y) for i in range(len(CHANNELS))]


def _transform_channels(
    calibrators: list[ChannelCalibrator], P: np.ndarray, M: np.ndarray
) -> np.ndarray:
    P_cal = np.full_like(P, np.nan, dtype=float)
    for idx, cal in enumerate(calibrators):
        P_cal[:, idx] = cal.transform(P, M)
    return P_cal


def _inner_oof_calibrated_scores(
    P_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    n_inner_splits: int,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Generate strictly out-of-fold calibrated scores inside an outer training fold."""
    unique_campaigns = np.unique(groups_tr)
    if len(unique_campaigns) < 2:
        raise ValueError(
            "Outer training fold must contain at least 2 distinct campaign_id values "
            "for inner GroupKFold calibration."
        )

    k_inner = min(n_inner_splits, len(unique_campaigns))
    sgkf_inner = StratifiedGroupKFold(n_splits=k_inner)
    P_oof = np.full_like(P_tr, np.nan, dtype=float)
    inner_audit: list[dict[str, object]] = []

    for inner_fold, (in_tr, in_va) in enumerate(sgkf_inner.split(P_tr, y_tr, groups=groups_tr)):
        tr_camps = set(groups_tr[in_tr])
        va_camps = set(groups_tr[in_va])
        assert tr_camps.isdisjoint(va_camps), "Campaign leakage detected in inner split."

        cals = _fit_channel_calibrators(P_tr[in_tr], M_tr[in_tr], y_tr[in_tr])
        P_oof[in_va] = _transform_channels(cals, P_tr[in_va], M_tr[in_va])
        inner_audit.append(
            {
                "inner_fold": inner_fold,
                "n_train": int(len(in_tr)),
                "n_val": int(len(in_va)),
                "train_campaigns": int(len(tr_camps)),
                "val_campaigns": int(len(va_camps)),
                "overlap_campaigns": int(len(tr_camps & va_camps)),
            }
        )

    return P_oof, inner_audit


def apply_scenario_mask(
    P: np.ndarray, M: np.ndarray, scenario: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return copies of (P, M) with a single modality removed for ablation scenarios."""
    P_out = P.copy()
    M_out = M.copy()
    drop_map = {"drop_email": 0, "drop_url": 1, "drop_dom": 2}
    if scenario in drop_map:
        col = drop_map[scenario]
        M_out[:, col] = 0
        P_out[:, col] = np.nan
    return P_out, M_out


def apply_prevalence_subsample(
    y: np.ndarray,
    target_prevalence: float = 0.05,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Subsample positives in a test fold to approximate target_prevalence.

    Never duplicates rows and never modifies training folds.
    """
    generator = rng or np.random.default_rng(42)
    neg_idx = np.flatnonzero(y == 0)
    pos_idx = np.flatnonzero(y == 1)
    if len(neg_idx) == 0 or len(pos_idx) == 0:
        return np.arange(len(y))

    target_pos = int(round(len(neg_idx) * target_prevalence / (1.0 - target_prevalence)))
    target_pos = max(1, min(len(pos_idx), target_pos))
    chosen_pos = generator.choice(pos_idx, size=target_pos, replace=False)
    selected = np.sort(np.concatenate([neg_idx, chosen_pos]))
    return selected


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    M: np.ndarray,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
    p_pass: float | None = None,
    p_block: float | None = None,
) -> dict[str, object]:
    """Compute metrics while separating no-evidence rows (never counted as pass)."""
    low = settings.P_PASS if p_pass is None else p_pass
    high = settings.P_BLOCK if p_block is None else p_block

    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    M_arr = np.asarray(M, dtype=int)

    n_total = int(len(y_arr))
    has_evidence = (M_arr.sum(axis=1) > 0) & np.isfinite(s_arr)
    no_ev_mask = M_arr.sum(axis=1) == 0
    n_no_evidence = int(no_ev_mask.sum())
    n_scored = int(has_evidence.sum())

    if n_scored == 0:
        return {
            "n_total": n_total,
            "n_scored": 0,
            "n_no_evidence": n_no_evidence,
            "no_evidence_rate": float(n_no_evidence / n_total) if n_total else 0.0,
            "n_pos_scored": 0,
            "n_neg_scored": 0,
            "phishing_prevalence_scored": np.nan,
            "threshold": threshold,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "fpr": np.nan,
            "roc_auc": np.nan,
            "n_pass_below_035": 0,
            "n_ambiguous_035_085": 0,
            "n_block_above_085": 0,
            "ambiguous_share_035_085": np.nan,
        }

    ys = y_arr[has_evidence]
    ss = s_arr[has_evidence]
    preds = (ss >= threshold).astype(int)

    n_pos = int((ys == 1).sum())
    n_neg = int((ys == 0).sum())
    fp = int(((preds == 1) & (ys == 0)).sum())
    tn = int(((preds == 0) & (ys == 0)).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    auc = float(roc_auc_score(ys, ss)) if len(np.unique(ys)) == 2 else np.nan

    n_pass = int((ss < low).sum())
    n_ambig = int(((ss >= low) & (ss <= high)).sum())
    n_block = int((ss > high).sum())

    return {
        "n_total": n_total,
        "n_scored": n_scored,
        "n_no_evidence": n_no_evidence,
        "no_evidence_rate": float(n_no_evidence / n_total) if n_total else 0.0,
        "n_pos_scored": n_pos,
        "n_neg_scored": n_neg,
        "phishing_prevalence_scored": float(n_pos / n_scored),
        "threshold": threshold,
        "precision": float(precision_score(ys, preds, zero_division=0)),
        "recall": float(recall_score(ys, preds, zero_division=0)),
        "f1": float(f1_score(ys, preds, zero_division=0)),
        "fpr": fpr,
        "roc_auc": auc,
        "n_pass_below_035": n_pass,
        "n_ambiguous_035_085": n_ambig,
        "n_block_above_085": n_block,
        "ambiguous_share_035_085": float(n_ambig / n_scored),
    }


def generate_simulated_dataset(
    n_campaigns: int = 30,
    samples_per_campaign: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate explicitly SIMULATED paired scores for harness verification only.

    Includes linkless rows (m_url=0, m_dom=0), unreachable DOM rows (m_dom=0),
    a small no-evidence slice (M=[0, 0, 0]), campaign shift, and mild
    miscalibration so calibration and GroupKFold are meaningfully exercised.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    idx = 0

    for c in range(n_campaigns):
        campaign_id = f"SIM-CAMP-{c:03d}"
        # ~30% phishing campaigns / prevalence so 5% test subsampling hits cleanly
        base_label = 1 if (c % 10) < 3 else 0
        camp_shift_email = rng.normal(0.0, 0.35)
        camp_shift_url = rng.normal(0.0, 0.35)
        camp_shift_dom = rng.normal(0.0, 0.35)

        for _ in range(samples_per_campaign):
            label = base_label
            # Mildly miscalibrated logits passed through sigmoid
            if label == 1:
                z_email = rng.normal(1.2, 1.0) + camp_shift_email
                z_url = rng.normal(1.1, 1.1) + camp_shift_url
                z_dom = rng.normal(1.5, 0.9) + camp_shift_dom
            else:
                z_email = rng.normal(-1.4, 1.0) + camp_shift_email
                z_url = rng.normal(-1.3, 1.0) + camp_shift_url
                z_dom = rng.normal(-1.7, 0.9) + camp_shift_dom

            # Deliberate overconfident bias before calibration
            p_email = float(1.0 / (1.0 + np.exp(-1.25 * z_email)))
            p_url = float(1.0 / (1.0 + np.exp(-1.25 * z_url)))
            p_dom = float(1.0 / (1.0 + np.exp(-1.25 * z_dom)))

            # Realistic missingness patterns
            draw = rng.random()
            if draw < 0.02:
                # No-evidence row: must never be counted as pass
                m_email, m_url, m_dom = 0, 0, 0
            elif draw < 0.14:
                # Linkless BEC / plain text email
                m_email, m_url, m_dom = 1, 0, 0
            elif draw < 0.30:
                # URL present, DOM unreachable
                m_email, m_url, m_dom = 1, 1, 0
            elif draw < 0.34:
                # Email missing, URL + DOM present
                m_email, m_url, m_dom = 0, 1, 1
            else:
                m_email, m_url, m_dom = 1, 1, 1

            rows.append(
                {
                    "sample_id": f"SIM-{idx:05d}",
                    "campaign_id": campaign_id,
                    "label": label,
                    "p_email": round(p_email, 6) if m_email == 1 else np.nan,
                    "m_email": m_email,
                    "p_url": round(p_url, 6) if m_url == 1 else np.nan,
                    "m_url": m_url,
                    "p_dom": round(p_dom, 6) if m_dom == 1 else np.nan,
                    "m_dom": m_dom,
                }
            )
            idx += 1

    return pd.DataFrame(rows)


def run_evaluation(
    df: pd.DataFrame,
    *,
    data_label: str,
    n_splits: int = 5,
    n_inner_splits: int = 4,
    target_prevalence: float = 0.05,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
    seed: int = 42,
) -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]
]:
    """Run leak-free campaign-grouped evaluation across scenarios and fusion methods.

    Returns:
        metrics_df: Summary metrics per (scenario, method).
        audit_df: Outer/inner split audit confirming zero campaign overlap.
        oof_store: Mapping scenario -> method -> (y_true, scores, M_eval) for plotting.
    """
    P, M, y, groups = extract_arrays(df)
    unique_campaigns = np.unique(groups)
    if len(unique_campaigns) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct campaigns for StratifiedGroupKFold({n_splits}), "
            f"got {len(unique_campaigns)}."
        )

    sgkf_outer = StratifiedGroupKFold(n_splits=n_splits)
    audit_rows: list[dict[str, object]] = []
    # Collect out-of-fold predictions per scenario & method
    collect: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {
        sc: {m: [] for m in METHODS} for sc in SCENARIOS
    }

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf_outer.split(P, y, groups=groups)):
        tr_camps = set(groups[tr_idx])
        te_camps = set(groups[te_idx])
        assert tr_camps.isdisjoint(te_camps), "Campaign leakage detected in outer split."

        # 1. Inner GroupKFold inside outer training fold to produce OOF calibrated
        #    channel scores for the stacker (never fit calibrators & stacker on same preds).
        P_oof_cal, inner_audit = _inner_oof_calibrated_scores(
            P[tr_idx], M[tr_idx], y[tr_idx], groups[tr_idx], n_inner_splits=n_inner_splits
        )
        ev_tr = M[tr_idx].sum(axis=1) > 0
        X_stack_tr = build_stacker_features(P_oof_cal[ev_tr], M[tr_idx][ev_tr])
        y_stack_tr = y[tr_idx][ev_tr]
        if len(np.unique(y_stack_tr)) < 2:
            raise ValueError(f"Outer fold {fold_idx} training evidence has fewer than 2 classes.")

        stacker = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)
        stacker.fit(X_stack_tr, y_stack_tr)

        # 2. Fit outer-fold channel calibrators on ALL outer training rows (present only).
        outer_cals = _fit_channel_calibrators(P[tr_idx], M[tr_idx], y[tr_idx])

        # Record split audit
        test_pos = int((y[te_idx] == 1).sum())
        test_neg = int((y[te_idx] == 0).sum())
        train_pos = int((y[tr_idx] == 1).sum())
        train_neg = int((y[tr_idx] == 0).sum())
        audit_rows.append(
            {
                "data_label": data_label,
                "outer_fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "train_pos": train_pos,
                "train_neg": train_neg,
                "n_test": int(len(te_idx)),
                "test_pos": test_pos,
                "test_neg": test_neg,
                "single_class_test_fold": bool(test_pos == 0 or test_neg == 0),
                "train_campaigns": int(len(tr_camps)),
                "test_campaigns": int(len(te_camps)),
                "outer_overlap_campaigns": int(len(tr_camps & te_camps)),
                "inner_folds": len(inner_audit),
                "inner_max_overlap": max(int(r["overlap_campaigns"]) for r in inner_audit),
                "calibrator_fallbacks": sum(int(c.used_identity_fallback) for c in outer_cals),
            }
        )

        # 3. Evaluate on outer test fold under each modality scenario.
        for sc in SCENARIOS:
            if sc == "prevalence_5pct":
                # Subsample the pooled out-of-fold test predictions below so unstratified
                # GroupKFold folds with 0 positives don't drag prevalence below ~5%.
                continue

            P_te_raw, M_te = apply_scenario_mask(P[te_idx], M[te_idx], sc)
            y_te = y[te_idx]

            P_te_cal = _transform_channels(outer_cals, P_te_raw, M_te)

            s_wavg = weighted_average(P_te_cal, M_te)
            s_nor = noisy_or(P_te_cal, M_te)

            s_stack = np.full(len(y_te), np.nan, dtype=float)
            ev_te = M_te.sum(axis=1) > 0
            if ev_te.any():
                X_stack_te = build_stacker_features(P_te_cal[ev_te], M_te[ev_te])
                s_stack[ev_te] = stacker.predict_proba(X_stack_te)[:, 1]

            collect[sc]["weighted_average"].append((y_te, s_wavg, M_te))
            collect[sc]["noisy_or"].append((y_te, s_nor, M_te))
            collect[sc]["stacker"].append((y_te, s_stack, M_te))

    # Aggregate out-of-fold predictions across outer folds
    metric_rows: list[dict[str, object]] = []
    oof_store: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        sc: {} for sc in SCENARIOS
    }
    for sc in SCENARIOS:
        if sc == "prevalence_5pct":
            # Build identical subsampled index mask on the pooled test-fold predictions
            # from all_modalities (never touches training folds).
            y_ref, _, _ = oof_store["all_modalities"]["noisy_or"]
            sub_idx = apply_prevalence_subsample(
                y_ref, target_prevalence=target_prevalence, rng=np.random.default_rng(seed)
            )
            for method in METHODS:
                y_base, s_base, M_base = oof_store["all_modalities"][method]
                y_all = y_base[sub_idx]
                s_all = s_base[sub_idx]
                M_all = M_base[sub_idx]
                oof_store[sc][method] = (y_all, s_all, M_all)

                m = compute_metrics(y_all, s_all, M_all, threshold=threshold)
                metric_rows.append(
                    {
                        "data_label": data_label,
                        "scenario": sc,
                        "method": method,
                        "noisy_or_weight": NOISY_OR_WEIGHT if method == "noisy_or" else np.nan,
                        "eval_mode": "test_fold_only",
                        **m,
                    }
                )
            continue

        for method in METHODS:
            parts = collect[sc][method]
            y_all = np.concatenate([p[0] for p in parts])
            s_all = np.concatenate([p[1] for p in parts])
            M_all = np.concatenate([p[2] for p in parts], axis=0)
            oof_store[sc][method] = (y_all, s_all, M_all)

            m = compute_metrics(y_all, s_all, M_all, threshold=threshold)
            metric_rows.append(
                {
                    "data_label": data_label,
                    "scenario": sc,
                    "method": method,
                    "noisy_or_weight": NOISY_OR_WEIGHT if method == "noisy_or" else np.nan,
                    "eval_mode": "test_mask",
                    **m,
                }
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(audit_rows), oof_store


def fit_meta_fusion_artifact(
    df: pd.DataFrame,
    *,
    data_label: str,
    n_inner_splits: int = 4,
) -> dict[str, object]:
    """Fit a leak-free meta-fusion artifact (calibrators + 7-feature stacker) for runtime inference.

    Uses inner StratifiedGroupKFold OOF calibrated scores to fit the stacker, then fits
    the final per-channel Platt calibrators on all present rows.
    """
    P, M, y, groups = extract_arrays(df)
    P_oof_cal, _ = _inner_oof_calibrated_scores(P, M, y, groups, n_inner_splits=n_inner_splits)

    ev = M.sum(axis=1) > 0
    X_stack = build_stacker_features(P_oof_cal[ev], M[ev])
    y_stack = y[ev]
    if len(np.unique(y_stack)) < 2:
        raise ValueError("Evidence rows must contain both classes to fit the stacker.")

    stacker = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000)
    stacker.fit(X_stack, y_stack)

    final_cals = _fit_channel_calibrators(P, M, y)
    calibrators_out: dict[str, dict[str, float] | None] = {}
    for ch, cal in zip(CHANNELS, final_cals, strict=True):
        if cal.model is None:
            calibrators_out[ch] = None
        else:
            calibrators_out[ch] = {
                "coef": float(cal.model.coef_[0, 0]),
                "intercept": float(cal.model.intercept_[0]),
            }

    coefs = stacker.coef_[0]
    return {
        "data_label": data_label,
        "weights": {ch: NOISY_OR_WEIGHT for ch in CHANNELS},
        "calibrators": calibrators_out,
        "meta_coefficients": {
            "beta_0": float(stacker.intercept_[0]),
            "beta_email": float(coefs[0]),
            "beta_url": float(coefs[1]),
            "beta_dom": float(coefs[2]),
            "beta_m_email": float(coefs[3]),
            "beta_m_url": float(coefs[4]),
            "beta_m_dom": float(coefs[5]),
            "gamma": float(coefs[6]),
        },
    }


def save_plots(
    metrics_df: pd.DataFrame,
    oof_store: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    output_dir: Path,
    data_label: str,
) -> list[Path]:
    """Generate static matplotlib PNG plots with explicit data-source labeling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{data_label}_"
    written: list[Path] = []

    # Plot 1: Summary bars across scenarios
    plot_metrics = [
        ("f1", "F1 Score (thr=0.50)"),
        ("fpr", "False Positive Rate (thr=0.50)"),
        ("roc_auc", "ROC-AUC"),
        ("ambiguous_share_035_085", "Share in [0.35, 0.85] Band"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    x = np.arange(len(SCENARIOS))
    width = 0.25

    for ax, (col, title) in zip(axes.flat, plot_metrics, strict=True):
        for i, method in enumerate(METHODS):
            sub = metrics_df[metrics_df["method"] == method].set_index("scenario")
            vals = [float(sub.loc[sc, col]) for sc in SCENARIOS]
            ax.bar(x + (i - 1) * width, vals, width, label=method)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(SCENARIOS, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"[{data_label}] Dioptra Phase 4 Fusion Comparison (StratifiedGroupKFold by campaign_id)",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        f"Data label: {data_label}. No-evidence rows (M=[0,0,0]) excluded from metrics and never counted as pass.",
        ha="center",
        fontsize=9,
        color="dimgray",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    p1 = output_dir / f"{prefix}fusion_metrics_by_scenario.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    written.append(p1)

    # Plot 2: ROC curves for all_modalities and prevalence_5pct
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, sc in zip(axes, ("all_modalities", "prevalence_5pct"), strict=True):
        for method in METHODS:
            y_all, s_all, M_all = oof_store[sc][method]
            has_ev = (M_all.sum(axis=1) > 0) & np.isfinite(s_all)
            if has_ev.sum() > 0 and len(np.unique(y_all[has_ev])) == 2:
                fpr_c, tpr_c, _ = roc_curve(y_all[has_ev], s_all[has_ev])
                auc_val = roc_auc_score(y_all[has_ev], s_all[has_ev])
                ax.plot(fpr_c, tpr_c, label=f"{method} (AUC={auc_val:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_title(f"{sc} [{data_label}]", fontsize=11)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        f"[{data_label}] Out-of-Fold ROC Curves (Inner+Outer StratifiedGroupKFold)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    p2 = output_dir / f"{prefix}roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    written.append(p2)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dioptra Phase 4 fusion evaluation harness.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--simulate",
        action="store_true",
        help="Run harness verification on explicitly labeled SIMULATED paired data.",
    )
    src.add_argument(
        "--input",
        type=Path,
        help="Path to a truly paired per-sample CSV matching REQUIRED_COLUMNS.",
    )
    parser.add_argument(
        "--data-label",
        type=str,
        default=None,
        help="Explicit label stamped into CSVs, filenames, and plots (defaults to SIMULATED for --simulate).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase4_simulated"),
        help="Directory to write CSV summaries and static matplotlib PNG plots.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-inner-splits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--export-artifact",
        type=Path,
        default=None,
        help="Optional path to write the fitted JSON meta-fusion artifact (calibrators + stacker).",
    )
    args = parser.parse_args(argv)

    if args.simulate:
        data_label = DATA_LABEL_SIMULATED
        df = generate_simulated_dataset(seed=args.seed)
    else:
        data_label = (args.data_label or "PAIRED_DATA").upper()
        df = pd.read_csv(args.input)

    metrics_df, audit_df, oof_store = run_evaluation(
        df,
        data_label=data_label,
        n_splits=args.n_splits,
        n_inner_splits=args.n_inner_splits,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = args.output_dir / f"{data_label}_fusion_metrics.csv"
    audit_csv = args.output_dir / f"{data_label}_split_audit.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    audit_df.to_csv(audit_csv, index=False)
    plots = save_plots(metrics_df, oof_store, args.output_dir, data_label=data_label)

    print(f"=== Dioptra Phase 4 Fusion Harness [{data_label}] ===")
    print(f"Rows: {len(df)} | Campaigns: {df['campaign_id'].nunique()}")
    print(f"Metrics CSV: {metrics_csv}")
    print(f"Split Audit CSV: {audit_csv}")
    if args.export_artifact is not None:
        artifact = fit_meta_fusion_artifact(
            df, data_label=data_label, n_inner_splits=args.n_inner_splits
        )
        args.export_artifact.parent.mkdir(parents=True, exist_ok=True)
        args.export_artifact.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
        print(f"Meta-Fusion Artifact: {args.export_artifact}")
    for p in plots:
        print(f"Plot: {p}")
    print()
    display_cols = [
        "scenario",
        "method",
        "n_scored",
        "n_no_evidence",
        "phishing_prevalence_scored",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "ambiguous_share_035_085",
    ]
    print(metrics_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
