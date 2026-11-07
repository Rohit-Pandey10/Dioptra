# Dioptra

An Explainable, Two-Tier Multi-Modal Machine-Learning Framework for Detecting Evolving Phishing Attacks Across Emails, URLs, and Asynchronous Webpage DOMs.

## Architecture Overview

Dioptra separates fast inline inspection from deep asynchronous sandboxing:

- **Tier 1 (Synchronous, Target <50 ms SLA):**
  - MIME & RFC 5322 header authentication parser (SPF, DKIM, DMARC alignment).
  - 15-feature lexical URL engine (CatBoost -> ONNX, target <5 ms).
  - Quantized DistilBERT text intent model (ONNX Runtime, target <45 ms).
- **Fusion & Tri-State Routing:**
  - Calibrated Probabilistic-OR + logistic meta-classifier with explicit modality presence mask $M = [m_{\text{email}}, m_{\text{url}}, m_{\text{dom}}]$.
  - Formula: $P_{\text{OR}} = 1 - \prod_{i} (1 - m_i \cdot w_i \cdot P_i)$.
  - Tri-State routing:
    - $P_{\text{fused}} < 0.35$ ($P_{\text{PASS}}$): Treat as low risk, allow normal delivery.
    - $P_{\text{fused}} > 0.85$ ($P_{\text{BLOCK}}$): High risk, flag or block according to mail-gateway policy.
    - $0.35 \le P_{\text{fused}} \le 0.85$: Ambiguous risk band, queue for asynchronous Tier-2 DOM inspection.
- **Tier 2 (Asynchronous Deep Sandbox):**
  - Celery + Redis task queue with Docker-isolated headless Playwright workers.
  - Extracts password inputs, external form actions, anchor-vs-visible-domain mismatches.
  - SSRF protection (loopback/private IP blocks, protocol restrictions).
  - Scored via LightGBM structural model with rule-based fallback.
- **Decoupled Forensics:**
  - Hop analysis on `Received:` headers to find true origin public IPs.
  - MaxMind GeoIP/ASN enrichment.
  - NetworkX campaign graph linking subnets and URLs for cluster detection.
- **Explainable AI (XAI):**
  - TreeSHAP for tabular features (URL and DOM).
  - Self-attention token weights for email text.
  - Dual-touchpoint interface: plain-language warning banner for end users and markdown SOC incident triage cards.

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
├── .env.example
├── Makefile
├── README.md
├── core/
│   ├── config.py           # Thresholds, timeouts, worker caps
│   └── schemas.py          # Shared Pydantic v2 data contracts
├── services/
│   ├── gateway/            # FastAPI entry point & callback router
│   ├── parser/             # MIME parsing & SPF/DKIM/DMARC auth
│   ├── tier1_models/       # URL CatBoost, DistilBERT, Meta-Fusion
│   ├── tier2_sandbox/      # Celery app, Playwright worker, LightGBM DOM scorer
│   ├── xai/                # TreeSHAP & template formatters
│   └── forensics/          # Received-hop analyzer & NetworkX campaign graph
└── tests/                  # Latency SLA, missing-modality, & service unit tests
```

## Getting Started

### 1. Environment Setup
```bash
# Python 3.11 required
pip install -e .
```

### 2. Run Verification
```bash
ruff check .
pytest
```
