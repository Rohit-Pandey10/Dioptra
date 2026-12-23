"""Collect real phishing/legitimate URLs and train Dioptra's LightGBM URL engine.

Data policy:
- Phishing URLs: Official OpenPhish community feed (recent commits from
  https://github.com/openphish/public_feed) and PhishTank verified online CSV
  when accessible without rate limiting.
- Legitimate URLs: Real full URLs with paths/queries collected from Wikimedia
  external links API and Hacker News story metadata API (never bare Tranco domains).
- Never fetches or opens any candidate phishing or legitimate target URL.

Evaluation guarantees:
- Exact URL deduplication and strict URL syntax filtering.
- Train/test split grouped strictly by registered domain (eTLD+1 or normalized IP)
  with an explicit zero-overlap assertion.
- Platt calibration fit strictly on inner domain-grouped out-of-fold predictions
  within the training set (never on test data).
- Reports measured Precision, Recall, F1, PR-AUC, ROC-AUC, and FPR on both the
  full held-out test set and a ~5% phishing prevalence test subsample.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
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

from core.config import settings
from services.eval.fusion_harness import apply_prevalence_subsample
from services.tier1_models.url_engine import (
    DEFAULT_MODEL_PATH,
    LexicalURLEngine,
    parse_url_strict,
)

USER_AGENT = "dioptra-url-research/0.1 (academic-phishing-detection-project)"
OPENPHISH_COMMITS_API = "https://api.github.com/repos/openphish/public_feed/commits"
OPENPHISH_RAW_TEMPLATE = "https://raw.githubusercontent.com/openphish/public_feed/{sha}/feed.txt"
PHISHTANK_ONLINE_GZ = "https://data.phishtank.com/data/online-valid.csv.gz"
WIKIPEDIA_API = (
    "https://en.wikipedia.org/w/api.php"
    "?action=query&generator=random&grnnamespace=0&grnlimit=50"
    "&prop=extlinks&ellimit=500&format=json"
)
WIKIDATA_SPARQL_API = "https://query.wikidata.org/sparql"
HN_STORIES_APIS = (
    "https://hacker-news.firebaseio.com/v0/topstories.json",
    "https://hacker-news.firebaseio.com/v0/beststories.json",
    "https://hacker-news.firebaseio.com/v0/newstories.json",
)
HN_ITEM_TEMPLATE = "https://hacker-news.firebaseio.com/v0/item/{item_id}.json"

# Exclude archival / wiki self-references that skew path structure in Wikipedia external links.
EXCLUDED_LEGIT_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "wikidata.org",
        "wiktionary.org",
        "wikisource.org",
        "wikiquote.org",
        "wikibooks.org",
        "wikinews.org",
        "archive.org",
        "archive.today",
        "archive.is",
        "archive.ph",
        "webcitation.org",
    }
)


def _http_get(url: str, timeout: float = 20.0, user_agent: str = USER_AGENT) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_openphish_urls(n_commits: int = 45) -> tuple[list[str], dict[str, Any]]:
    """Fetch verified phishing URLs from official OpenPhish public_feed GitHub commits."""
    meta: dict[str, Any] = {
        "source": "OpenPhish Community Feed (github.com/openphish/public_feed)",
        "requested_commits": n_commits,
        "commits_fetched": 0,
        "date_range_utc": [],
        "commit_shas": [],
        "raw_lines": 0,
        "unique_urls": 0,
    }
    commits_data = json.loads(
        _http_get(f"{OPENPHISH_COMMITS_API}?per_page={min(100, n_commits)}").decode("utf-8")
    )

    urls: list[str] = []
    seen: set[str] = set()
    dates: list[str] = []
    shas: list[str] = []

    def _fetch_one(commit: dict[str, Any]) -> tuple[str, str, str] | None:
        sha = commit["sha"]
        date = commit["commit"]["author"]["date"]
        raw_url = OPENPHISH_RAW_TEMPLATE.format(sha=sha)
        try:
            body = _http_get(raw_url, timeout=15.0).decode("utf-8", errors="ignore")
            return sha, date, body
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_fetch_one, commits_data[:n_commits]))

    for res in results:
        if res is None:
            continue
        sha, date, body = res
        meta["commits_fetched"] += 1
        dates.append(date)
        shas.append(sha[:10])
        for line in body.splitlines():
            u = line.strip()
            if not u:
                continue
            meta["raw_lines"] += 1
            if u not in seen:
                seen.add(u)
                urls.append(u)

    if dates:
        meta["date_range_utc"] = [min(dates), max(dates)]
    meta["commit_shas"] = shas[:5] + (["..."] if len(shas) > 10 else []) + shas[-5:] if len(shas) > 10 else shas
    meta["unique_urls"] = len(urls)
    return urls, meta


def try_fetch_phishtank_urls() -> tuple[list[str], dict[str, Any]]:
    """Attempt to fetch PhishTank verified online CSV; return empty list if rate-limited."""
    meta: dict[str, Any] = {
        "source": "PhishTank online-valid.csv.gz",
        "status": "not_attempted",
        "unique_urls": 0,
    }
    try:
        raw_gz = _http_get(
            PHISHTANK_ONLINE_GZ,
            timeout=20.0,
            user_agent="phishtank/dioptra-url-research",
        )
        csv_bytes = gzip.decompress(raw_gz)
        df = pd.read_csv(io.BytesIO(csv_bytes), usecols=["url"])
        urls = df["url"].dropna().astype(str).str.strip().unique().tolist()
        meta["status"] = "ok"
        meta["unique_urls"] = len(urls)
        return urls, meta
    except Exception as exc:
        meta["status"] = f"unavailable ({exc})"
        return [], meta


def fetch_wikipedia_legit_urls(
    target_urls: int = 7000,
    max_requests: int = 30,
    max_per_domain: int = 5,
) -> tuple[list[str], dict[str, Any]]:
    """Collect real legitimate full URLs (with paths) via Wikimedia's external-links API."""
    urls: list[str] = []
    seen: set[str] = set()
    domain_counts: dict[str, int] = {}
    requests_made = 0
    raw_seen = 0

    for _ in range(max_requests):
        if len(urls) >= target_urls:
            break
        try:
            payload = json.loads(_http_get(WIKIPEDIA_API, timeout=15.0).decode("utf-8"))
        except Exception:
            time.sleep(0.5)
            continue
        requests_made += 1
        pages = payload.get("query", {}).get("pages", {})
        for page in pages.values():
            for link_obj in page.get("extlinks", []):
                u = (link_obj.get("*") or link_obj.get("url") or "").strip()
                if not u:
                    continue
                if u.startswith("//"):
                    u = f"https:{u}"
                raw_seen += 1
                if u in seen:
                    continue
                parsed = parse_url_strict(u)
                if parsed is None:
                    continue
                if parsed.registered_domain in EXCLUDED_LEGIT_DOMAINS:
                    continue
                if domain_counts.get(parsed.registered_domain, 0) >= max_per_domain:
                    continue
                seen.add(u)
                domain_counts[parsed.registered_domain] = (
                    domain_counts.get(parsed.registered_domain, 0) + 1
                )
                urls.append(u)
        time.sleep(0.15)

    meta = {
        "source": "English Wikipedia external links via Wikimedia Action API (prop=extlinks)",
        "api_requests": requests_made,
        "raw_links_inspected": raw_seen,
        "collected_urls": len(urls),
        "unique_registered_domains": len(domain_counts),
        "max_per_domain_cap": max_per_domain,
    }
    return urls, meta


def fetch_wikidata_legit_urls(
    limit: int = 4000,
    max_per_domain: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    """Collect real official website URLs (short paths and roots) via Wikidata SPARQL (P856)."""
    urls: list[str] = []
    seen: set[str] = set()
    domain_counts: dict[str, int] = {}
    raw_seen = 0

    sparql = f"SELECT ?url WHERE {{ ?item wdt:P856 ?url }} LIMIT {int(limit)}"
    query_url = f"{WIKIDATA_SPARQL_API}?format=json&query={urllib.parse.quote(sparql)}"
    status = "ok"
    try:
        payload = json.loads(_http_get(query_url, timeout=25.0).decode("utf-8"))
        for binding in payload.get("results", {}).get("bindings", []):
            u = str(binding.get("url", {}).get("value") or "").strip()
            if not u:
                continue
            raw_seen += 1
            if u in seen:
                continue
            parsed = parse_url_strict(u)
            if parsed is None or parsed.registered_domain in EXCLUDED_LEGIT_DOMAINS:
                continue
            if domain_counts.get(parsed.registered_domain, 0) >= max_per_domain:
                continue
            seen.add(u)
            domain_counts[parsed.registered_domain] = domain_counts.get(parsed.registered_domain, 0) + 1
            urls.append(u)
    except Exception as exc:
        status = f"unavailable ({exc})"

    meta = {
        "source": "Wikidata Official Websites (property P856 via SPARQL)",
        "status": status,
        "raw_links_inspected": raw_seen,
        "collected_urls": len(urls),
        "unique_registered_domains": len(domain_counts),
        "max_per_domain_cap": max_per_domain,
    }
    return urls, meta


def fetch_hn_legit_urls(
    max_items: int = 350,
    max_per_domain: int = 5,
) -> tuple[list[str], dict[str, Any]]:
    """Collect real tech/news/docs URLs from Hacker News story metadata JSON API."""
    story_ids: list[int] = []
    seen_ids: set[int] = set()
    for api_url in HN_STORIES_APIS:
        try:
            ids = json.loads(_http_get(api_url, timeout=15.0).decode("utf-8"))
            for sid in ids:
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    story_ids.append(int(sid))
        except Exception:
            continue

    urls: list[str] = []
    seen: set[str] = set()
    domain_counts: dict[str, int] = {}
    inspected = 0

    def _fetch_hn_item(sid: int) -> dict[str, Any] | None:
        try:
            item = json.loads(
                _http_get(HN_ITEM_TEMPLATE.format(item_id=sid), timeout=10.0).decode("utf-8")
            )
            return item if isinstance(item, dict) else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        items = list(pool.map(_fetch_hn_item, story_ids[:max_items]))

    for item in items:
        if item is None:
            continue
        inspected += 1
        u = str(item.get("url") or "").strip()
        if not u or u in seen:
            continue
        parsed = parse_url_strict(u)
        if parsed is None or parsed.registered_domain in EXCLUDED_LEGIT_DOMAINS:
            continue
        if domain_counts.get(parsed.registered_domain, 0) >= max_per_domain:
            continue
        seen.add(u)
        domain_counts[parsed.registered_domain] = domain_counts.get(parsed.registered_domain, 0) + 1
        urls.append(u)

    meta = {
        "source": "Hacker News Firebase Story Metadata API (top/best/new stories)",
        "items_inspected": inspected,
        "collected_urls": len(urls),
        "unique_registered_domains": len(domain_counts),
        "max_per_domain_cap": max_per_domain,
    }
    return urls, meta


def build_clean_dataset(
    phish_records: list[tuple[str, str]],
    legit_records: list[tuple[str, str]],
    *,
    max_per_domain: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, deduplicate, cap URLs per registered domain, and audit class/path statistics."""
    rows: list[dict[str, Any]] = []
    dropped_unparseable = 0

    for label, records in ((1, phish_records), (0, legit_records)):
        for url, source in records:
            parsed = parse_url_strict(url)
            if parsed is None:
                dropped_unparseable += 1
                continue
            rows.append(
                {
                    "url": parsed.raw_url,
                    "label": label,
                    "source": source,
                    "registered_domain": parsed.registered_domain,
                    "has_non_root_path": int(len(parsed.path) > 1),
                    "has_query": int(len(parsed.query) > 0),
                    "path_length": len(parsed.path),
                }
            )

    raw_df = pd.DataFrame(rows)
    n_parseable = len(raw_df)

    # Remove exact duplicate URLs across conflicting labels first, then within same label.
    label_counts = raw_df.groupby("url")["label"].nunique()
    conflicting_urls = set(label_counts[label_counts > 1].index)
    if conflicting_urls:
        raw_df = raw_df[~raw_df["url"].isin(conflicting_urls)].copy()

    dedup_df = raw_df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    n_duplicates_removed = n_parseable - len(dedup_df) - len(conflicting_urls)

    # Deterministically shuffle and apply symmetric max-per-domain cap per class so no
    # single cloud/hosting domain dominates either training or evaluation.
    n_before_domain_cap = len(dedup_df)
    if max_per_domain > 0:
        dedup_df = (
            dedup_df.sample(frac=1.0, random_state=seed)
            .groupby(["label", "registered_domain"], sort=False)
            .head(max_per_domain)
            .reset_index(drop=True)
        )
    n_domain_cap_removed = n_before_domain_cap - len(dedup_df)

    phish_df = dedup_df[dedup_df["label"] == 1]
    legit_df = dedup_df[dedup_df["label"] == 0]
    phish_domains = set(phish_df["registered_domain"])
    legit_domains = set(legit_df["registered_domain"])

    stats = {
        "n_raw_input": len(phish_records) + len(legit_records),
        "n_dropped_unparseable": dropped_unparseable,
        "n_conflicting_urls_removed": len(conflicting_urls),
        "n_exact_duplicates_removed": int(max(0, n_duplicates_removed)),
        "max_per_domain_cap": max_per_domain,
        "n_removed_by_domain_cap": int(n_domain_cap_removed),
        "n_final_rows": int(len(dedup_df)),
        "n_phishing": int(len(phish_df)),
        "n_legitimate": int(len(legit_df)),
        "phishing_prevalence": round(float(len(phish_df) / len(dedup_df)), 6),
        "n_phishing_domains": len(phish_domains),
        "n_legitimate_domains": len(legit_domains),
        "n_shared_domains_across_classes": len(phish_domains & legit_domains),
        "legit_pct_with_non_root_path": round(float(legit_df["has_non_root_path"].mean() * 100.0), 2),
        "phish_pct_with_non_root_path": round(float(phish_df["has_non_root_path"].mean() * 100.0), 2),
        "legit_pct_with_query": round(float(legit_df["has_query"].mean() * 100.0), 2),
        "phish_pct_with_query": round(float(phish_df["has_query"].mean() * 100.0), 2),
        "legit_median_path_len": float(legit_df["path_length"].median()),
        "phish_median_path_len": float(phish_df["path_length"].median()),
    }
    return dedup_df, stats


def _compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    preds = (p >= threshold).astype(int)

    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")

    return {
        "n_samples": int(len(y)),
        "n_phishing": int((y == 1).sum()),
        "n_legitimate": int((y == 0).sum()),
        "phishing_prevalence": round(float(y.mean()), 6),
        "threshold": threshold,
        "precision": round(float(precision_score(y, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 6),
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "fpr": round(fpr, 6),
        "brier_score": round(float(brier_score_loss(y, p)), 6),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7))), 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_pass_below_035": int((p < settings.P_PASS).sum()),
        "n_ambiguous_035_085": int(((p >= settings.P_PASS) & (p <= settings.P_BLOCK)).sum()),
        "n_block_above_085": int((p > settings.P_BLOCK).sum()),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    seed: int = 42,
    n_outer_splits: int = 5,
    n_inner_splits: int = 4,
) -> dict[str, Any]:
    """Train LightGBM URL model with domain-grouped splits and OOF Platt calibration."""
    extractor = LexicalURLEngine(model_path=Path("__nonexistent__"))
    feature_names = extractor.FEATURE_NAMES

    # Extract feature matrix strictly from URL strings
    print(f"Extracting lexical features for {len(df)} URLs...", flush=True)
    feature_rows = [extractor.extract_features(u) for u in df["url"].tolist()]
    X = pd.DataFrame(feature_rows, columns=feature_names).to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    domains = df["registered_domain"].astype(str).to_numpy()
    print("Running domain-grouped split and inner CV...", flush=True)

    # Outer split: StratifiedGroupKFold by registered_domain (fold 0 = 20% test, 80% train)
    sgkf_outer = StratifiedGroupKFold(n_splits=n_outer_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf_outer.split(X, y, groups=domains))

    train_domains = set(domains[train_idx])
    test_domains = set(domains[test_idx])
    overlap = train_domains & test_domains
    assert len(overlap) == 0, f"Registered domain leakage detected: {len(overlap)} domains!"

    X_tr, y_tr, d_tr = X[train_idx], y[train_idx], domains[train_idx]
    y_te = y[test_idx]

    lgb_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 25,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "is_unbalance": False,
        "seed": seed,
        "verbose": -1,
        "num_threads": 2,
    }

    # Inner domain-grouped CV on training split for early stopping + OOF Platt calibration
    sgkf_inner = StratifiedGroupKFold(n_splits=n_inner_splits, shuffle=True, random_state=seed)
    oof_raw_margins = np.zeros(len(y_tr), dtype=float)
    best_iters: list[int] = []
    inner_max_overlap = 0

    for fold_i, (in_tr, in_va) in enumerate(sgkf_inner.split(X_tr, y_tr, groups=d_tr)):
        in_overlap = len(set(d_tr[in_tr]) & set(d_tr[in_va]))
        assert in_overlap == 0, "Inner domain leakage detected!"
        inner_max_overlap = max(inner_max_overlap, in_overlap)

        dtrain = lgb.Dataset(X_tr[in_tr], label=y_tr[in_tr], feature_name=feature_names)
        dval = lgb.Dataset(
            X_tr[in_va], label=y_tr[in_va], feature_name=feature_names, reference=dtrain
        )
        booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=800,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_iter = int(booster.best_iteration or 200)
        best_iters.append(best_iter)
        oof_raw_margins[in_va] = booster.predict(
            X_tr[in_va], num_iteration=best_iter, raw_score=True
        )
        print(f"  Inner fold {fold_i + 1}/{n_inner_splits}: best_iter={best_iter}", flush=True)

    final_num_rounds = int(round(float(np.median(best_iters))))

    # Fit Platt calibrator strictly on OOF raw margins from the training set
    calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
    calibrator.fit(oof_raw_margins.reshape(-1, 1), y_tr)
    platt_coef = float(calibrator.coef_[0, 0])
    platt_intercept = float(calibrator.intercept_[0])

    # Compare calibrated vs uncalibrated OOF log-loss on training split only
    oof_raw_probs = 1.0 / (1.0 + np.exp(-np.clip(oof_raw_margins, -40.0, 40.0)))
    oof_cal_probs = calibrator.predict_proba(oof_raw_margins.reshape(-1, 1))[:, 1]
    oof_ll_raw = float(log_loss(y_tr, np.clip(oof_raw_probs, 1e-7, 1.0 - 1e-7)))
    oof_ll_cal = float(log_loss(y_tr, np.clip(oof_cal_probs, 1e-7, 1.0 - 1e-7)))
    use_platt = oof_ll_cal <= oof_ll_raw

    # Refit final LightGBM booster on full 80% training split
    full_train_ds = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names)
    final_booster = lgb.train(
        lgb_params,
        full_train_ds,
        num_boost_round=final_num_rounds,
    )

    # Save LightGBM text model + metadata JSON
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    final_booster.save_model(str(model_output_path))

    # Build feature importances (gain)
    gains = final_booster.feature_importance(importance_type="gain")
    importance_ranked = sorted(
        [(name, round(float(g), 2)) for name, g in zip(feature_names, gains, strict=True)],
        key=lambda kv: kv[1],
        reverse=True,
    )

    meta_payload: dict[str, Any] = {
        "model_type": "lightgbm_gbdt",
        "lightgbm_version": lgb.__version__,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "feature_names": feature_names,
        "num_boost_round": final_num_rounds,
        "inner_cv_best_iterations": best_iters,
        "oof_logloss_raw": round(oof_ll_raw, 6),
        "oof_logloss_platt": round(oof_ll_cal, 6),
        "platt_calibration": (
            {
                "input": "raw_margin",
                "coef": round(platt_coef, 8),
                "intercept": round(platt_intercept, 8),
            }
            if use_platt
            else None
        ),
        "top_features_by_gain": importance_ranked[:10],
    }

    meta_path = model_output_path.with_name(f"{model_output_path.stem}_meta.json")
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Reload through LexicalURLEngine to evaluate the exact production inference path!
    prod_engine = LexicalURLEngine(model_path=model_output_path)
    test_urls = df.iloc[test_idx]["url"].tolist()
    test_probs_list = prod_engine.predict_batch(test_urls)
    assert all(p is not None for p in test_probs_list), "Unexpected None on validated test URLs."
    test_probs = np.array(test_probs_list, dtype=float)

    # Full held-out test metrics (at 0.50 and Dioptra's P_BLOCK=0.85)
    full_test_metrics = _compute_binary_metrics(y_te, test_probs, threshold=0.50)
    full_test_at_block = _compute_binary_metrics(y_te, test_probs, threshold=settings.P_BLOCK)

    # ~5% phishing prevalence test evaluation (applied strictly to held-out test split, no duplicates)
    sub_idx = apply_prevalence_subsample(
        y_te, target_prevalence=0.05, rng=np.random.default_rng(seed)
    )
    prev5_metrics = _compute_binary_metrics(y_te[sub_idx], test_probs[sub_idx], threshold=0.50)
    prev5_at_block = _compute_binary_metrics(
        y_te[sub_idx], test_probs[sub_idx], threshold=settings.P_BLOCK
    )

    # Also compute mean/std across 20 seeds of ~5% test subsampling for stability check
    mc_prec, mc_rec, mc_f1, mc_prauc, mc_fpr = [], [], [], [], []
    for s in range(20):
        idx_s = apply_prevalence_subsample(
            y_te, target_prevalence=0.05, rng=np.random.default_rng(100 + s)
        )
        m_s = _compute_binary_metrics(y_te[idx_s], test_probs[idx_s], threshold=0.50)
        mc_prec.append(m_s["precision"])
        mc_rec.append(m_s["recall"])
        mc_f1.append(m_s["f1"])
        mc_prauc.append(m_s["pr_auc"])
        mc_fpr.append(m_s["fpr"])

    prev5_mc_summary = {
        "n_trials": 20,
        "precision_mean": round(float(np.mean(mc_prec)), 4),
        "precision_std": round(float(np.std(mc_prec)), 4),
        "recall_mean": round(float(np.mean(mc_rec)), 4),
        "recall_std": round(float(np.std(mc_rec)), 4),
        "f1_mean": round(float(np.mean(mc_f1)), 4),
        "f1_std": round(float(np.std(mc_f1)), 4),
        "pr_auc_mean": round(float(np.mean(mc_prauc)), 4),
        "pr_auc_std": round(float(np.std(mc_prauc)), 4),
        "fpr_mean": round(float(np.mean(mc_fpr)), 4),
        "fpr_std": round(float(np.std(mc_fpr)), 4),
    }

    # Single-URL inference latency benchmark on 200 real test URLs
    sample_latency_urls = test_urls[: min(200, len(test_urls))]
    # Warm up
    _ = prod_engine.predict_proba(sample_latency_urls[0])
    latencies_ms: list[float] = []
    for u in sample_latency_urls:
        t0 = time.perf_counter()
        _ = prod_engine.predict_proba(u)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latency_summary = {
        "n_urls_timed": len(latencies_ms),
        "median_ms": round(float(np.median(latencies_ms)), 4),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "max_ms": round(float(np.max(latencies_ms)), 4),
        "sla_target_ms": settings.URL_MODEL_TIMEOUT_MS,
    }

    split_audit = {
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_phishing": int((y_tr == 1).sum()),
        "train_legitimate": int((y_tr == 0).sum()),
        "test_phishing": int((y_te == 1).sum()),
        "test_legitimate": int((y_te == 0).sum()),
        "train_domains": len(train_domains),
        "test_domains": len(test_domains),
        "outer_domain_overlap": len(overlap),
        "inner_cv_max_domain_overlap": inner_max_overlap,
    }

    report = {
        "model_path": str(model_output_path),
        "meta_path": str(meta_path),
        "split_audit": split_audit,
        "full_test_metrics": full_test_metrics,
        "full_test_metrics_at_p_block": full_test_at_block,
        "prevalence_5pct_test_metrics": prev5_metrics,
        "prevalence_5pct_metrics_at_p_block": prev5_at_block,
        "prevalence_5pct_20trial_summary": prev5_mc_summary,
        "latency_benchmark": latency_summary,
        "top_features_by_gain": importance_ranked[:10],
    }

    # Persist evaluation summary into metadata JSON as well
    meta_payload["split_audit"] = split_audit
    meta_payload["full_test_metrics"] = full_test_metrics
    meta_payload["prevalence_5pct_test_metrics"] = prev5_metrics
    meta_payload["latency_benchmark"] = latency_summary
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Dioptra's LightGBM lexical URL model.")
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        default=None,
        help="Optional pre-collected CSV with columns (url, label, source). If omitted, fetches live feeds.",
    )
    parser.add_argument(
        "--save-dataset-csv",
        type=Path,
        default=None,
        help="Optional path to save the cleaned dataset CSV locally for reproducibility.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination path for saved LightGBM Booster text file.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional JSON path to write the full measured training & evaluation report.",
    )
    parser.add_argument("--openphish-commits", type=int, default=45)
    parser.add_argument("--wiki-target-urls", type=int, default=7000)
    parser.add_argument("--wiki-max-requests", type=int, default=30)
    parser.add_argument("--wikidata-limit", type=int, default=4000)
    parser.add_argument("--hn-max-items", type=int, default=350)
    parser.add_argument(
        "--extra-phish-csv",
        type=Path,
        default=None,
        help="Optional CSV of previously fetched PhishTank/OpenPhish rows to include.",
    )
    parser.add_argument("--max-per-domain", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source_notes: dict[str, Any] = {
        "collected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    }

    if args.dataset_csv is not None:
        raw_df = pd.read_csv(args.dataset_csv)
        if not {"url", "label"}.issubset(raw_df.columns):
            raise ValueError("dataset-csv must contain 'url' and 'label' columns.")
        src_col = raw_df["source"] if "source" in raw_df.columns else pd.Series("csv", index=raw_df.index)
        phish_recs = [
            (str(u), str(s))
            for u, lbl, s in zip(raw_df["url"], raw_df["label"], src_col, strict=True)
            if int(lbl) == 1
        ]
        legit_recs = [
            (str(u), str(s))
            for u, lbl, s in zip(raw_df["url"], raw_df["label"], src_col, strict=True)
            if int(lbl) == 0
        ]
        source_notes["mode"] = f"loaded_from_csv:{args.dataset_csv}"
    else:
        print("Fetching phishing URLs from OpenPhish public feed...")
        op_urls, op_meta = fetch_openphish_urls(n_commits=args.openphish_commits)
        print(f"  OpenPhish: {len(op_urls)} unique URLs across {op_meta['commits_fetched']} snapshots.")

        print("Checking PhishTank verified online CSV...")
        pt_urls, pt_meta = try_fetch_phishtank_urls()
        print(f"  PhishTank: {pt_meta['status']} ({len(pt_urls)} URLs).")

        print("Fetching legitimate URLs with real paths from Wikimedia API...", flush=True)
        wiki_urls, wiki_meta = fetch_wikipedia_legit_urls(
            target_urls=args.wiki_target_urls,
            max_requests=args.wiki_max_requests,
        )
        print(
            f"  Wikimedia: {len(wiki_urls)} URLs across {wiki_meta['unique_registered_domains']} domains.",
            flush=True,
        )

        print("Fetching legitimate official website URLs from Wikidata P856...", flush=True)
        wd_urls, wd_meta = fetch_wikidata_legit_urls(limit=args.wikidata_limit)
        print(
            f"  Wikidata: {len(wd_urls)} URLs across {wd_meta['unique_registered_domains']} domains.",
            flush=True,
        )

        print("Fetching legitimate URLs with real paths from Hacker News API...", flush=True)
        hn_urls, hn_meta = fetch_hn_legit_urls(max_items=args.hn_max_items)
        print(
            f"  Hacker News: {len(hn_urls)} URLs across {hn_meta['unique_registered_domains']} domains.",
            flush=True,
        )

        phish_recs = [(u, "openphish") for u in op_urls] + [(u, "phishtank") for u in pt_urls]
        if args.extra_phish_csv is not None and args.extra_phish_csv.exists():
            extra_df = pd.read_csv(args.extra_phish_csv)
            extra_phish = extra_df[extra_df["label"] == 1]
            src_series = (
                extra_phish["source"]
                if "source" in extra_phish.columns
                else pd.Series("extra_phish", index=extra_phish.index)
            )
            phish_recs.extend(
                (str(u), str(s))
                for u, s in zip(extra_phish["url"], src_series, strict=True)
            )
            source_notes["extra_phish_csv"] = {
                "path": str(args.extra_phish_csv),
                "rows_added": int(len(extra_phish)),
                "source_breakdown": extra_phish["source"].value_counts().to_dict()
                if "source" in extra_phish.columns
                else {},
            }

        legit_recs = (
            [(u, "wikipedia_extlinks") for u in wiki_urls]
            + [(u, "wikidata_p856") for u in wd_urls]
            + [(u, "hackernews") for u in hn_urls]
        )
        source_notes["sources"] = {
            "openphish": op_meta,
            "phishtank": pt_meta,
            "wikipedia_extlinks": wiki_meta,
            "wikidata_p856": wd_meta,
            "hackernews": hn_meta,
        }

    df, dataset_stats = build_clean_dataset(
        phish_recs,
        legit_recs,
        max_per_domain=args.max_per_domain,
        seed=args.seed,
    )
    if args.save_dataset_csv is not None:
        args.save_dataset_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.save_dataset_csv, index=False)

    print(
        f"Cleaned dataset: {dataset_stats['n_final_rows']} URLs "
        f"(phishing={dataset_stats['n_phishing']} across {dataset_stats['n_phishing_domains']} domains, "
        f"legit={dataset_stats['n_legitimate']} across {dataset_stats['n_legitimate_domains']} domains)."
    )
    print(
        f"Non-root path share: legit={dataset_stats['legit_pct_with_non_root_path']}%, "
        f"phishing={dataset_stats['phish_pct_with_non_root_path']}%."
    )

    report = train_and_evaluate(
        df,
        model_output_path=args.model_output,
        seed=args.seed,
    )
    full_report = {
        "source_notes": source_notes,
        "dataset_stats": dataset_stats,
        **report,
    }

    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("\n=== Split Audit ===")
    print(json.dumps(report["split_audit"], indent=2))
    print("\n=== Held-Out Test Metrics (Full Test Prevalence) ===")
    print(json.dumps(report["full_test_metrics"], indent=2))
    print("\n=== Held-Out Test Metrics (~5% Phishing Prevalence, Test-Only Subsample) ===")
    print(json.dumps(report["prevalence_5pct_test_metrics"], indent=2))
    print("\n=== ~5% Prevalence 20-Trial Stability Summary ===")
    print(json.dumps(report["prevalence_5pct_20trial_summary"], indent=2))
    print("\n=== Single-URL Inference Latency ===")
    print(json.dumps(report["latency_benchmark"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
