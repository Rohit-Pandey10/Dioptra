# DOM Structural Model (`DOMScorer`): Data, Calibration & Evaluation

Documents the trained LightGBM DOM classifier ([dom_scorer.py](../services/tier2_sandbox/dom_scorer.py)) saved at [dom_lgbm.txt](../services/tier2_sandbox/artifacts/dom_lgbm.txt) and [dom_lgbm_meta.json](../services/tier2_sandbox/artifacts/dom_lgbm_meta.json).

All 24 structural features are extracted offline via the exact production `extract_dom_indicators(html, url)` function in [playwright_worker.py](../services/tier2_sandbox/playwright_worker.py). No live target URL is ever fetched during training or evaluation.

---

## 1. Dataset (`phreshphish/phreshphish`, CC-BY-4.0)
- **Train shards** (`data/train-000.parquet` + `data/train-001.parquet`): **6,780** real HTML-URL pages (`44.3%` phishing, `3,849` registered domains, collected `2024-07-02` → `2025-09-08`).
- **Temporal held-out test shard** (`data/test-000.parquet`): **1,000** newer real HTML-URL pages (`45.3%` phishing, `797` registered domains, collected `2025-09-08` → `2025-12-16`).
- **Domain overlap between train and temporal test:** `115` domains (strict unseen-domain metrics are also reported separately below).

---

## 2. Training & Calibration ([scripts/train_dom_model.py](../scripts/train_dom_model.py))
- 5-fold `StratifiedGroupKFold` grouped by registered domain (`eTLD+1`) strictly inside the training split.
- Early-stopping `best_iteration` per fold: `[378, 426, 208, 198, 353]` → median **`353`**.
- Platt scaling fitted strictly on out-of-fold raw margins (`coef = 1.0013`, `intercept = 0.5194`).
- Artifact size: **`1.19 MB`** (`dom_lgbm.txt`).
- Average single-page `DOMScorer.score_dom()` latency: **`0.0393 ms`**.

---

## 3. Measured Temporal Test Results

| Evaluation Slice | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | Brier | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full temporal test (`n=1,000`) | `0.50` | **0.9387** | **0.9353** | **0.8499** | 0.8910 | 0.8124 | 0.0823 | 0.1014 | 0.0580 |
| **Unseen-domain temporal test** | `0.50` | **0.9232** | **0.9284** | **0.8312** | 0.8834 | 0.7847 | 0.0995 | 0.1187 | 0.0738 |

### Top 10 Features by LightGBM Split Gain
1. `total_anchors` (`38,814.99`)
2. `html_length_log` (`12,633.03`)
3. `script_tag_count` (`11,360.10`)
4. `external_anchor_ratio` (`9,982.07`)
5. `visible_text_ratio` (`7,772.62`)
6. `iframe_count` (`6,117.48`)
7. `null_anchor_ratio` (`4,918.98`)
8. `external_resource_ratio` (`4,500.44`)
9. `total_inputs` (`4,439.76`)
10. `external_script_ratio` (`3,773.31`)

---

## 4. Feature Ablation (Page-Size Shortcut Check)
Single-fold domain-grouped ablation (`StratifiedGroupKFold`, train `6,780` -> temporal test `1,000`):

| Configuration | Features | ROC-AUC | PR-AUC | F1@0.50 | `BENIGN_HTML` Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `full_24_features` | 24 | `0.9366` | `0.9323` | `0.8035` | `0.8773` |
| `drop_html_length_log` | 23 | `0.9281` | `0.9199` | `0.7765` | `0.5742` |
| `drop_html_len_and_total_anchors` | 22 | `0.9190` | `0.9117` | `0.7913` | `0.4205` |
| `cap_total_anchors_50_drop_html_len` | 23 | `0.9252` | `0.9183` | `0.7847` | `0.5596` |
| `security_only_core` | 21 | `0.9133` | `0.9037` | `0.7933` | `0.5276` |

Dropping both `html_length_log` and `total_anchors` only reduces ROC-AUC by **-0.0176** (`0.9366 -> 0.9190`), confirming that the vast majority of discriminative power comes from structural/security cues rather than raw page size—while cutting the false-positive score on tiny 15-line `BENIGN_HTML` fixtures from `0.8773` down to `0.4205`.

## 5. Known Limitation
- **Minimal synthetic HTML stubs:** Because real benign websites typically carry rich navigation, scripts, and larger HTML (`total_anchors` and `html_length_log` are the top two signals on PhreshPhish), ultra-minimal 10–15 line synthetic HTML test fixtures (like `BENIGN_HTML` in `tests/sandbox/fixture_server.py`) look structurally similar to stripped-down phishing landing pages and score high (`0.8995`) under the real LightGBM model. The deterministic rule-based fallback (`DOMScorer(model_path="/nonexistent")`) scores `BENIGN_HTML` at `0.05`.
- **Pairing for fusion:** Held-out `p_dom` predictions matching `fusion_harness.py` are exported to `results/dom_scorer_test_preds.csv`. Scaling training up to additional `phreshphish` shards is straightforward via `python -m scripts.train_dom_model --train-parquets ...`.
