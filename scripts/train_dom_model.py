"""Train, calibrate, and evaluate Dioptra's Tier-2 LightGBM DOMScorer on PhreshPhish HTML.

Extracts all structural features offline via the exact production
``extract_dom_indicators(html, url)`` function (never opens or fetches any URL).

Usage:
    python -m scripts.train_dom_model \
        --train-parquets data/dom/phreshphish_train_000.parquet data/dom/phreshphish_train_001.parquet \
        --test-parquets data/dom/phreshphish_test_000.parquet \
        --output-dir services/tier2_sandbox/artifacts \
        --export-predictions results/dom_scorer_test_preds.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from services.tier2_sandbox.dom_scorer import (
    DOM_FEATURE_NAMES,
    DOMScorer,
    dom_features_to_vector,
)
from services.tier2_sandbox.playwright_worker import (
    extract_dom_indicators,
    get_effective_domain,
)

LOGGER = logging.getLogger("dioptra.train_dom_model")
MAX_HTML_CHARS = 1_000_000


def _extract_row(args: tuple[str, str]) -> tuple[list[float], str]:
    html, url = args
    safe_html = (html or "")[:MAX_HTML_CHARS]
    safe_url = url or "https://example.invalid/"
    feats = extract_dom_indicators(safe_html, safe_url)
    vec = dom_features_to_vector(feats, DOM_FEATURE_NAMES)
    dom = get_effective_domain(safe_url) or "unknown"
    return vec, dom


def load_and_extract_parquet(paths: list[str], workers: int) -> pd.DataFrame:
    """Load PhreshPhish parquet shards and extract structural DOM features offline."""
    frames: list[pd.DataFrame] = []
    for p in paths:
        cols = ["sha256", "url", "html", "label", "target", "date"]
        df = pd.read_parquet(p, columns=cols)
        frames.append(df)
        LOGGER.info("Loaded %d rows from %s", len(df), p)

    raw = pd.concat(frames, ignore_index=True)
    raw = raw.drop_duplicates(subset=["sha256"]).reset_index(drop=True)
    raw = raw[raw["html"].fillna("").str.len() > 0].reset_index(drop=True)
    raw["y"] = raw["label"].map({"benign": 0, "phish": 1})
    raw = raw.dropna(subset=["y"]).reset_index(drop=True)
    raw["y"] = raw["y"].astype(int)

    pairs = list(zip(raw["html"].astype(str).tolist(), raw["url"].astype(str).tolist(), strict=True))
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_extract_row, pairs, chunksize=32))
    else:
        results = [_extract_row(pair) for pair in pairs]
    elapsed = time.perf_counter() - t0
    LOGGER.info("Extracted DOM features for %d pages in %.1fs (%d workers)", len(results), elapsed, workers)

    vectors = np.asarray([r[0] for r in results], dtype=np.float32)
    domains = [r[1] for r in results]

    feat_df = pd.DataFrame(vectors, columns=DOM_FEATURE_NAMES)
    feat_df["sample_id"] = raw["sha256"].astype(str)
    feat_df["domain"] = domains
    feat_df["target"] = raw["target"].fillna("").astype(str)
    feat_df["date"] = raw["date"].astype(str)
    feat_df["label"] = raw["y"].to_numpy()
    return feat_df


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fpr),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6))),
        "ece": compute_ece(y_true, y_prob),
    }


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train calibrated LightGBM DOMScorer on PhreshPhish.")
    parser.add_argument("--train-parquets", nargs="+", required=True)
    parser.add_argument("--test-parquets", nargs="+", required=True)
    parser.add_argument("--output-dir", default="services/tier2_sandbox/artifacts")
    parser.add_argument("--export-predictions", default="results/dom_scorer_test_preds.csv")
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_df = load_and_extract_parquet(args.train_parquets, workers=args.workers)
    test_df = load_and_extract_parquet(args.test_parquets, workers=args.workers)

    train_domains = set(train_df["domain"].unique())
    test_domains = set(test_df["domain"].unique())
    overlap_domains = train_domains & test_domains
    LOGGER.info(
        "Train: %d rows (pos=%.1f%%, %d domains) | Test (temporal): %d rows (pos=%.1f%%, %d domains) | Domain overlap: %d",
        len(train_df),
        100.0 * train_df["label"].mean(),
        len(train_domains),
        len(test_df),
        100.0 * test_df["label"].mean(),
        len(test_domains),
        len(overlap_domains),
    )

    X_train = train_df[DOM_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=int)
    groups = train_df["domain"].to_numpy()

    X_test = test_df[DOM_FEATURE_NAMES].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=int)

    # Strict domain-grouped 5-fold CV for best_iteration + out-of-fold Platt scaling
    params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
        "random_state": args.seed,
        "n_jobs": 1,
        "verbose": -1,
    }

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof_raw = np.zeros(len(train_df), dtype=np.float64)
    best_iters: list[int] = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_train, y_train, groups=groups), start=1):
        dtrain = lgb.Dataset(X_train[tr_idx], label=y_train[tr_idx], feature_name=DOM_FEATURE_NAMES)
        dval = lgb.Dataset(X_train[va_idx], label=y_train[va_idx], reference=dtrain)
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=800,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iters.append(int(booster.best_iteration))
        oof_raw[va_idx] = booster.predict(X_train[va_idx], raw_score=True, num_threads=1)
        va_probs = 1.0 / (1.0 + np.exp(-oof_raw[va_idx]))
        LOGGER.info(
            "Fold %d | best_iter=%d | val_roc_auc=%.4f | val_pr_auc=%.4f",
            fold,
            booster.best_iteration,
            roc_auc_score(y_train[va_idx], va_probs),
            average_precision_score(y_train[va_idx], va_probs),
        )

    final_rounds = int(np.median(best_iters))
    LOGGER.info("Selected median best_iteration=%d from %s", final_rounds, best_iters)

    # Fit Platt scaling strictly on out-of-fold raw margins
    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(oof_raw.reshape(-1, 1), y_train)
    platt_coef = float(platt.coef_[0, 0])
    platt_intercept = float(platt.intercept_[0])
    LOGGER.info("Fitted Platt scaling: coef=%.4f intercept=%.4f", platt_coef, platt_intercept)

    # Train final model on full train split
    dfull = lgb.Dataset(X_train, label=y_train, feature_name=DOM_FEATURE_NAMES)
    final_model = lgb.train(params, dfull, num_boost_round=final_rounds)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "dom_lgbm.txt"
    meta_path = output_dir / "dom_lgbm_meta.json"
    final_model.save_model(str(model_path))

    # Feature importance by gain
    gains = final_model.feature_importance(importance_type="gain")
    top_features = sorted(
        zip(DOM_FEATURE_NAMES, [round(float(g), 2) for g in gains], strict=True),
        key=lambda x: x[1],
        reverse=True,
    )

    # Evaluate temporal test set strictly via production DOMScorer reload
    test_raw = final_model.predict(X_test, raw_score=True, num_threads=1)
    test_probs = 1.0 / (1.0 + np.exp(-(platt_coef * test_raw + platt_intercept)))

    # Zero-overlap temporal test slice (completely unseen domains!)
    unseen_mask = ~test_df["domain"].isin(train_domains).to_numpy()

    metrics_all_050 = evaluate_probs(y_test, test_probs, threshold=0.50)
    metrics_all_085 = evaluate_probs(y_test, test_probs, threshold=0.85)
    metrics_unseen_050 = (
        evaluate_probs(y_test[unseen_mask], test_probs[unseen_mask], threshold=0.50)
        if unseen_mask.sum() > 0 and len(set(y_test[unseen_mask])) == 2
        else {}
    )

    # Also write metadata first so DOMScorer reload test can use Platt calibration
    meta_payload = {
        "model_type": "lightgbm_binary",
        "dataset": "phreshphish/phreshphish",
        "train_shards": args.train_parquets,
        "test_shards": args.test_parquets,
        "feature_names": DOM_FEATURE_NAMES,
        "num_boost_round": final_rounds,
        "cv_best_iterations": best_iters,
        "platt_calibration": {
            "coef": platt_coef,
            "intercept": platt_intercept,
            "input": "raw_margin",
        },
        "split_audit": {
            "train_rows": int(len(train_df)),
            "train_pos_rate": round(float(y_train.mean()), 4),
            "train_domains": int(len(train_domains)),
            "test_rows": int(len(test_df)),
            "test_pos_rate": round(float(y_test.mean()), 4),
            "test_domains": int(len(test_domains)),
            "domain_overlap_count": int(len(overlap_domains)),
            "unseen_test_rows": int(unseen_mask.sum()),
        },
        "test_metrics_at_050": metrics_all_050,
        "test_metrics_at_085": metrics_all_085,
        "test_metrics_unseen_domains_at_050": metrics_unseen_050,
        "top_features_by_gain": [
            {"feature": name, "gain": gain} for name, gain in top_features[:12]
        ],
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Quick latency benchmark through DOMScorer
    scorer = DOMScorer(model_path=model_path)
    sample_dicts = [
        dict(zip(DOM_FEATURE_NAMES, X_test[i].tolist(), strict=True))
        for i in range(min(200, len(X_test)))
    ]
    t0 = time.perf_counter()
    for d in sample_dicts:
        scorer.score_dom(d)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(sample_dicts))
    meta_payload["avg_scoring_latency_ms"] = round(avg_ms, 4)
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Export held-out predictions matching fusion_harness.py schema
    preds_path = Path(args.export_predictions)
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sample_id": test_df["sample_id"],
            "campaign_id": test_df["domain"],
            "label": y_test,
            "p_dom": np.round(test_probs, 6),
            "m_dom": 1,
        }
    ).to_csv(preds_path, index=False)

    print("\n=== SAVED ARTIFACTS ===")
    print(f"Model: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    print(f"Meta:  {meta_path}")
    print(f"Preds: {preds_path}")
    print("\n=== TEMPORAL TEST METRICS (threshold=0.50) ===")
    print(json.dumps(metrics_all_050, indent=2))
    print("\n=== UNSEEN-DOMAIN TEST METRICS (threshold=0.50) ===")
    print(json.dumps(metrics_unseen_050, indent=2))
    print("\n=== TOP 10 FEATURES BY GAIN ===")
    for name, gain in top_features[:10]:
        print(f"  {name}: {gain}")
    print(f"\nAvg DOMScorer.score_dom() latency: {avg_ms:.4f} ms")


if __name__ == "__main__":
    main()
