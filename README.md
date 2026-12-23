# Dioptra

An Explainable, Two-Tier Multi-Modal Machine-Learning Framework for Detecting Evolving Phishing Attacks Across Emails, URLs, and Asynchronous Webpage DOMs.

## Architecture Overview

Dioptra separates fast inline inspection from deep asynchronous sandboxing:

- **Tier 1 (Synchronous, Target `<50 ms` SLA — measured `8.9–12.4 ms` median end-to-end):**
  - MIME & RFC 5322 header authentication parser (`services/parser/`: SPF, DKIM, DMARC alignment).
  - **23-feature lexical URL engine** (`services/tier1_models/url_engine.py`, LightGBM `url_lgbm.txt` with Platt calibration; median `<1 ms`, zero network/DNS calls).
  - **INT8 quantized DistilBERT text intent model** (`services/tier1_models/text_engine.py`, ONNX Runtime CPU `model_int8.onnx`; p50 `15.6 ms` / p95 `26.0 ms` in standalone benchmark).
- **Calibrated Late Fusion & Tri-State Routing:**
  - Calibrated Probabilistic-OR + 7-feature logistic meta-stacker (`[P*M, M, P_OR]`) with explicit modality presence mask $M = [m_{\text{email}}, m_{\text{url}}, m_{\text{dom}}]$.
  - Runtime artifact `services/models/weights/meta_fusion.json` (exported via `scripts/fit_meta_fusion.py`, explicitly stamped `SYNTHETIC_PAIRED` until truly joint enterprise `.eml` + DOM logs are collected).
  - Tri-State routing (with separate `no_evidence` guard for `M = [0, 0, 0]`):
    - `p_fused < 0.35` (`P_PASS`): Low risk, allow normal delivery.
    - `p_fused > 0.85` (`P_BLOCK`): High risk, block/quarantine.
    - `0.35 <= p_fused <= 0.85`: Ambiguous risk band — enqueue Tier-2 DOM inspection when a URL is present (`AMBIGUOUS`), or `FLAG` otherwise.
- **Tier 2 (Asynchronous Deep Sandbox):**
  - Celery + Redis task queue with Docker-isolated headless Playwright workers (`services/tier2_sandbox/`).
  - **24-feature LightGBM DOMScorer** (`dom_lgbm.txt`, trained & Platt-calibrated on `phreshphish/phreshphish`).
  - SSRF protection (loopback/private/link-local IP blocks, protocol restrictions). **Known limitation:** Python-side DNS check before Playwright navigation leaves a TOCTOU DNS rebinding window; mitigate at the container network layer with egress firewall rules blocking RFC 1918, loopback, and `169.254.169.254/32`.
  - Asynchronous re-fusion webhook (`POST /api/v1/sandbox/callback`) + polling endpoint (`GET /api/v1/scan/{scan_id}`, Redis-backed with TTL and in-memory fallback).
- **Single-Pass Explainable AI (XAI):**
  - Exact tree-path-dependent **TreeSHAP** (`services/xai/treeshap_engine.py`, using LightGBM native `pred_contrib=True` with `shap.TreeExplainer` fallback).
  - Deterministic, zero-LLM-latency **end-user warning banners** and **SOC Markdown triage cards** (`services/xai/template_formatter.py`).
  - Lazy DistilBERT self-attention extraction (`DistilBertTextEngine.extract_token_attentions()`), kept off the `<50 ms` inline critical path.
- **Decoupled Forensics (`services/forensics/`):**
  - `Received:` hop analysis to identify originating public IPs.
  - MaxMind GeoIP/ASN enrichment.
  - NetworkX campaign graph clustering subnets, sender domains, and target URLs.
- **Local Hostile-Safe Test UI (`ui/`):**
  - Offline-first React + Vite split-pane workbench proxying `/api/v1/*` to the FastAPI gateway.
  - Displays live vs. fallback engine telemetry dynamically from `/api/v1/health` and `Verdict.engine_status`, supports `GET /api/v1/scan/{scan_id}` Tier-2 polling, and renders all `.eml` content strictly as plain text.

## Model Metrics & Known Limitations

| Model | Artifact | Held-Out ROC-AUC | Notes / Known Limitations |
| :--- | :--- | ---: | :--- |
| Tier-1A Text (`DistilBertTextEngine`) | `model_int8.onnx` (gitignored, 64.3 MB) | `0.9974` | Trained on a 12,059 / 87,934 email subset (MPS/compute budget). Per-corpus AUC is 0.9883–1.0000, but recall on `Nazario` is **78.57%** and polite linkless BEC (`03_bec_no_link.eml`) can score low. |
| Tier-1B URL (`LexicalURLEngine`) | `url_lgbm.txt` (committed) | `0.9247` (`0.9313` on PhreshPhish test) | **17.47% FPR at `0.50`** on unseen domains (3.48% at `0.85`). Without domain allowlists, bare corporate paths like `https://example.com/digest/december` score elevated raw `p_url` (`0.6564`). See [docs/url_model_data_and_eval.md](docs/url_model_data_and_eval.md). |
| Tier-2 DOM (`DOMScorer`) | `dom_lgbm.txt` (committed) | `0.9387` (`0.9232` unseen domains) | Feature ablation confirms `0.9190` AUC remains without `html_length_log` and `total_anchors`, though those two features inflate risk on ultra-minimal synthetic HTML fixtures. See [docs/dom_model_data_and_eval.md](docs/dom_model_data_and_eval.md). |
| Late Fusion (`meta_fusion.json`) | `services/models/weights/meta_fusion.json` | `0.9852` (`SYNTHETIC_PAIRED`) | Cuts FPR from `20.22%` (uncalibrated Noisy-OR) to `5.38%` across balanced missing-modality patterns. Trained on genuinely paired PhreshPhish URL+DOM scores + class-stratified real DistilBERT text scores — explicitly stamped `SYNTHETIC_PAIRED`. |

## Team Subsystem Responsibilities

| Subsystem Focus | Team Member | Primary Modules |
| :--- | :--- | :--- |
| **Late-fusion meta-classifier & pipeline** | Vraj Prajapati (C183) | `services/tier1_models/meta_fusion.py`, `services/gateway/` |
| **Lexical URL engine & RFE features** | Shaurya Jain (C145) | `services/tier1_models/url_engine.py` |
| **Email Transformer & attention XAI** | Vignesh Nair (C177) | `services/tier1_models/text_engine.py`, `services/xai/` |
| **Playwright DOM sandbox & forensics** | Rohit Pandey (C133) | `services/tier2_sandbox/`, `services/forensics/` |

## Repository Structure

```
dioptra/
├── pyproject.toml
├── docker-compose.yml
├── Makefile
├── DESIGN.md
├── core/
│   ├── config.py           # Thresholds, timeouts, worker caps
│   └── schemas.py          # Shared Pydantic v2 data contracts
├── docs/                   # Model data, split audits, ablations, known issues
├── scripts/
│   ├── download_weights.py # Check/download gitignored Tier-1A ONNX weights
│   ├── fit_meta_fusion.py  # Export calibrated SYNTHETIC_PAIRED meta_fusion.json
│   ├── train_dom_model.py  # Train/calibrate LightGBM DOMScorer on PhreshPhish
│   └── train_url_model.py  # Train/calibrate LightGBM LexicalURLEngine
├── services/
│   ├── gateway/            # FastAPI entry point, callback & GET /scan/{scan_id}
│   ├── parser/             # MIME parsing & SPF/DKIM/DMARC auth
│   ├── tier1_models/       # DistilBERT ONNX, 23-feat LightGBM URL, Meta-Fusion
│   ├── tier2_sandbox/      # Celery app, Playwright worker, 24-feat LightGBM DOM
│   ├── xai/                # TreeSHAP engine & banner/SOC template formatters
│   └── forensics/          # Received-hop analyzer & NetworkX campaign graph
├── tests/                  # SLA, missing-modality, XAI, gateway & sandbox tests
└── ui/                     # Local hostile-safe React + Vite testing workbench
```

## Getting Started

### 1. Environment Setup
```bash
# Python 3.11 required
pip install -e ".[all]"
python -m scripts.download_weights
```

> **macOS arm64 note:** Set `OMP_NUM_THREADS=1` when running the gateway, scripts, or pytest locally to avoid OpenMP thread contention between LightGBM, PyTorch, and ONNX Runtime.

### 2. Run Gateway & Test UI
```bash
# Terminal 1 — FastAPI Gateway (http://127.0.0.1:8000)
OMP_NUM_THREADS=1 uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Test UI (http://localhost:5173)
cd ui && npm install && npm run dev
```

### 3. Run Verification
```bash
ruff check .
OMP_NUM_THREADS=1 pytest -v
```
