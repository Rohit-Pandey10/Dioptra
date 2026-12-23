# Lexical URL Model: Data Sources, Split Audit, and Measured Evaluation

This note documents the real-world URL datasets, cleaning pipeline, domain-grouped split audit, and measured evaluation results for Dioptra's Tier-1B LightGBM lexical URL classifier ([url_engine.py](../services/tier1_models/url_engine.py)).

All numbers below are directly measured from [scripts/train_url_model.py](../scripts/train_url_model.py) against the saved artifact [url_lgbm.txt](../services/tier1_models/artifacts/url_lgbm.txt) and [url_lgbm_meta.json](../services/tier1_models/artifacts/url_lgbm_meta.json). No candidate phishing or legitimate target URL is ever opened or fetched during data collection, training, or inference.

---

## 1. Data Sources (Collected 2026-12-23 UTC)

### Phishing URLs (`label = 1`)
- **PhishTank Verified Online Feed** (`https://data.phishtank.com/data/online-valid.csv.gz`): 40,670 verified active phishing URLs fetched directly from PhishTank.
- **OpenPhish Public Community Feed** (`https://github.com/openphish/public_feed`, 50 official twice-daily commits spanning `2026-11-29T00:00:11Z` through `2026-12-23T12:00:08Z`): 13,680 unique verified phishing URLs.

### Legitimate URLs (`label = 0`) — Real Paths (Not Bare Tranco Domains)
To avoid the classic lexical-dataset pitfall where bare Tranco homepages (`https://example.com/`) make path presence a trivial label leak, legitimate URLs were collected from real public web link corpora containing genuine paths, subdirectories, and query parameters alongside organic root URLs:
- **English Wikipedia External Links** (`en.wikipedia.org/w/api.php`, `prop=extlinks`): 3,401 full URLs across 2,092 domains (96.36% with non-root paths). Wiki self-domains and web archive domains (`wikipedia.org`, `wikimedia.org`, `archive.org`, etc.) are excluded.
- **Wikidata Official Websites** (`query.wikidata.org/sparql`, property `wdt:P856`): 3,429 real organization, government, university, and project URLs across 3,081 domains (42.85% with non-root paths), balancing deep Wikipedia citation paths with legitimate shorter URLs.
- **Hacker News Story Metadata API** (`hacker-news.firebaseio.com/v0/` top/best/new stories): 283 tech, documentation, blog, and news URLs across 227 domains (91.42% with non-root paths).

> **Note on team Drive datasets:** The team Google Drive `Datasets` folder lists Kaggle URL datasets (including PhiUSIIL, which relies on bare Tranco domains for legitimate URLs, and requires Kaggle API credentials) and `phreshphish/phreshphish` (~193 GB with full HTML). `scripts/train_url_model.py --dataset-csv <path>` also supports retraining on any local CSV containing `(url, label[, source])`.

---

## 2. Cleaning, Deduplication, and Path-Distribution Audit

1. Strict string-only validation via `parse_url_strict` (HTTP/HTTPS only, valid host/IP, no control/whitespace characters, offline `tldextract` with `suffix_list_urls=()` and `cache_dir=False`).
2. Exact URL deduplication and removal of any conflicting-label URLs.
3. Symmetric per-domain cap of **at most 5 URLs per `(label, registered_domain)`** (deterministic shuffle with `seed=42`) so high-volume shared hosting/QR domains (e.g., `pages.dev`, `qrco.de`, `web.app`) cannot dominate training or test metrics.

| Class | Source | Cleaned URLs | Unique Registered Domains | Non-Root Path Share |
| :--- | :--- | ---: | ---: | ---: |
| Legitimate (`0`) | `wikipedia_extlinks` | 3,356 | 2,091 | 96.36% |
| Legitimate (`0`) | `wikidata_p856` | 3,412 | 3,078 | 42.85% |
| Legitimate (`0`) | `hackernews` | 268 | 227 | 91.42% |
| **Legitimate Total** | | **7,036** | **5,262** | **70.22%** |
| Phishing (`1`) | `phishtank` | 6,387 | 4,571 | 58.89% |
| Phishing (`1`) | `openphish` | 3,241 | 2,311 | 53.10% |
| **Phishing Total** | | **9,628** | **6,767** | **56.94%** |
| **Combined Dataset** | | **16,664** | **12,006** (23 shared across classes) | — |

- Median path length: legitimate `20.0` chars, phishing `6.0` chars.
- Query parameter share: legitimate `8.74%`, phishing `13.93%`.

---

## 3. Domain-Grouped Split & Calibration Audit

Every URL's registered domain (`eTLD+1`, or normalized IP address literal for IP hosts) is kept strictly inside either train or test using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`:

| Split Audit Metric | Measured Value |
| :--- | ---: |
| Training rows | 13,330 (7,702 phishing / 5,628 legitimate) |
| Held-out test rows | 3,334 (1,926 phishing / 1,408 legitimate) |
| Training registered domains | 9,599 |
| Held-out test registered domains | 2,407 |
| **Outer train/test registered domain overlap** | **0** |
| **Inner 4-fold CV max registered domain overlap** | **0** |

Inside the 80% training split, 4-fold domain-grouped CV selects the LightGBM boosting rounds (median `best_iteration = 270` across `[327, 291, 250, 220]`) and generates strictly out-of-fold raw margins (`raw_score=True`) to fit a Platt scaling calibrator. Test data is never touched during training, early stopping, or calibration.

---

## 4. Measured Evaluation Results (Held-Out Unseen Registered Domains)

All metrics below are measured by reloading the saved LightGBM artifact through `LexicalURLEngine`:

### Summary Metrics

| Evaluation Slice | Threshold | Samples (`pos / neg`) | Prevalence | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full held-out test | `0.50` | 3,334 (`1,926 / 1,408`) | 57.77% | 0.8704 | 0.8577 | 0.8640 | 0.9466 | 0.9247 | 0.1747 |
| Full held-out test (`P_BLOCK`) | `0.85` | 3,334 (`1,926 / 1,408`) | 57.77% | 0.9614 | 0.6340 | 0.7641 | 0.9466 | 0.9247 | 0.0348 |
| **~5% prevalence test (seed=42)** | `0.50` | 1,482 (`74 / 1,408`) | 4.99% | **0.1800** | **0.7297** | **0.2888** | **0.5097** | **0.8769** | **0.1747** |
| **~5% prevalence test (`P_BLOCK`)** | `0.85` | 1,482 (`74 / 1,408`) | 4.99% | **0.4302** | **0.5000** | **0.4625** | **0.5097** | **0.8769** | **0.0348** |
| ~5% prevalence (20-trial mean ± std) | `0.50` | 1,482 (`74 / 1,408`) | 4.99% | 0.2022 ± 0.0056 | 0.8426 ± 0.0294 | 0.3261 ± 0.0095 | 0.6142 ± 0.0324 | — | 0.1747 ± 0.0000 |

- The ~5% prevalence evaluation uses `services.eval.fusion_harness.apply_prevalence_subsample` strictly on the held-out test split (retaining all 1,408 unseen legitimate URLs and subsampling 74 unseen phishing URLs without replacement or duplication).
- Calibration on full held-out test: Brier score `0.1091`, log-loss `0.3456`.
- Dioptra tri-state band distribution on the ~5% prevalence slice (`n = 1,482`):
  - `< 0.35` (`PASS`): 1,037 URLs
  - `[0.35, 0.85]` (`AMBIGUOUS`, eligible for Tier-2 DOM sandbox): 359 URLs
  - `> 0.85` (`BLOCK`): 86 URLs (`37` TP, `49` FP; FPR `3.48%`)

### Single-URL Inference Latency (200 Held-Out Test URLs)
- Median: **0.595 ms** (vs. Dioptra's `< 5 ms` Tier-1B target in `core/config.py`)
- p95: 17.68 ms (Windows single-thread scheduling spikes during background test load)

### Top 10 Features by LightGBM Split Gain
1. `path_length` (15,272.21)
2. `suspicious_tld_flag` (11,729.35)
3. `host_entropy` (10,438.63)
4. `char_entropy` (9,034.71)
5. `digit_count` (6,872.71)
6. `subdomain_depth` (5,819.46)
7. `tld_length` (5,577.87)
8. `host_length` (5,518.83)
9. `digit_letter_ratio` (5,254.14)
10. `special_char_count` (4,728.56)

---

## 5. Known Limitations & Integration Notes

- **Base-rate effect at 5% prevalence:** Because the model is trained on a ~58% phishing / ~42% legitimate lexical corpus without external domain reputation or allowlists, evaluating at a fixed `0.50` threshold under 5% real-world prevalence yields 17.47% FPR and ~0.18–0.20 precision. Raising the decision threshold to Dioptra's `P_BLOCK = 0.85` cuts FPR to **3.48%** while routing intermediate scores `[0.35, 0.85]` to the Tier-2 DOM sandbox and combining `p_url` with `p_email` in `meta_fusion.py` / `fusion_harness.py` (which performs per-channel Platt calibration on paired email data).
- **Legitimate login/auth paths:** Purely lexical inspection cannot know whether `https://github.com/login` is an authentic login page or an impersonation without domain reputation or email/DOM context; those signals intentionally belong in Dioptra's email text model and Tier-2 DOM sandbox.
- **No-evidence contract:** Emails with zero URLs or only unparseable URLs emit `p_url = None` and `m_url = 0` (exported as empty/`NaN` `p_url` with `m_url = 0` by `services/eval/export_url_scores.py`), never `0.0`.
