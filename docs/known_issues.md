# Known Issues (Phase 1–3 Code Audit)

This document tracks issues identified in existing Phase 1–3 modules during Phase 4 setup. Per the Phase 4 boundary, `services/tier1_models/meta_fusion.py` and `services/gateway/router.py` were **not** modified on `feat/phase4-fusion-eval`.

## `services/tier1_models/meta_fusion.py`

1. **Stacker omits raw modality presence flags `M`:**
   - When `meta_coefficients` is supplied, `fuse_modalities` computes
     `sigmoid(beta_0 + sum(beta_i * m_i * P_i) + gamma * P_OR)`.
   - It does **not** include the raw binary mask `M = [m_email, m_url, m_dom]` as features (`[P*M, M, noisy-OR]`). Without `M`, the linear model cannot distinguish a genuinely benign score (`P_i = 0.0, m_i = 1`) from an absent modality (`m_i = 0`).
2. **All-missing modality rows (`[0, 0, 0]`) route to `VerdictStatus.PASS`:**
   - `compute_probabilistic_or` returns `0.0` when `m_email == m_url == m_dom == 0`.
   - `fuse_modalities` then evaluates `0.0 < P_PASS (0.35)` and returns `VerdictStatus.PASS`. Rows with no available evidence should be treated as a separate `"no evidence"` / indeterminate outcome, never as `pass`.
3. **Rounding before threshold comparison:**
   - Both `compute_probabilistic_or` (`round(p_or, 4)`) and `fuse_modalities` (`round(_sigmoid(z), 4)`) round probabilities before comparing against `P_PASS` / `P_BLOCK`, which can flip borderline decisions (e.g., `0.34996` -> `0.3500`).
4. **Silent mismatch between `p_*` values and `modality_mask`:**
   - If `modality_mask=[1, 0, 0]` is passed with `p_email=None`, `compute_probabilistic_or` silently defaults `p_email` to `0.0` instead of raising a validation error.
   - `ModalityScores.compute_mask_if_empty` in `core/schemas.py` only auto-computes the mask when `modality_mask == [0, 0, 0]`, so an explicitly partial mask can silently ignore a non-`None` probability.
5. **Unvalidated `weights`:**
   - `compute_probabilistic_or` does not validate that `w_i` lies in `(0, 1]`; instead it silently clamps `term_i` after multiplying.

## `services/gateway/router.py`

1. **`POST /api/v1/sandbox/callback` does not re-fuse with Tier-1 scores:**
   - The docstring says it updates the verdict and re-fuses scores, but the implementation overwrites `p_fused = p_dom` directly without retrieving the message's Tier-1 `p_email`/`p_url` or calling `fuse_modalities`.
2. **Unreachable sandbox page returns hardcoded `p_fused = 0.40` (and inconsistent status):**
   - When `result.reachable` is `False`, `sandbox_callback` sets `p_fused = 0.40` regardless of Tier-1 risk.
   - If `result.reachable` is `False` and `result.error_message` is `None`, it returns `VerdictStatus.PASS` with `p_fused = 0.40`, contradicting `P_PASS = 0.35`.
3. **Callback verdict omits `modality_scores`:**
   - `sandbox_callback` returns `Verdict(..., modality_scores=None)` rather than recording `[m_email, m_url, m_dom]`.
4. **Inline scan hardcodes `m_email = 1` and uses heuristic stubs:**
   - `scan_inline` calls keyword/regex stub functions (`_compute_stub_email_score`, `_compute_stub_url_score`) rather than `DistilBertTextEngine` / `LexicalURLEngine`.
   - `m_email` is always set to `1` even when both `subject` and `body_plain` are empty, causing an empty email to score `0.10` (`PASS`) instead of `"no evidence"`.
5. **Non-routable `callback_url` from gateway host binding:**
   - `scan_inline` builds `callback_url = f"http://{settings.GATEWAY_HOST}:{settings.GATEWAY_PORT}/api/v1/sandbox/callback"`. With the default `GATEWAY_HOST=0.0.0.0`, that URL is not routable from a separate Celery worker container.
