# Known Issues (Phase 1–3 Code Audit)

This document tracks issues identified in Phase 1–3 modules during Phase 4 setup and their resolution status.

## `services/tier1_models/meta_fusion.py`

1. **[Resolved] Stacker omits raw modality presence flags `M`:**
   - `fuse_modalities` now includes `beta_m_email`, `beta_m_url`, and `beta_m_dom` over raw binary flags `M = [m_email, m_url, m_dom]`, matching `[P*M, M, noisy-OR]`.
2. **[Resolved] All-missing modality rows (`[0, 0, 0]`) route to `VerdictStatus.PASS`:**
   - `compute_probabilistic_or` returns `None` when `M == [0, 0, 0]` and `fuse_modalities` returns `VerdictStatus.NO_EVIDENCE` (`p_fused=None`), never `PASS`.
3. **[Resolved] Rounding before threshold comparison:**
   - Threshold checks against `P_PASS` / `P_BLOCK` now compare unrounded probabilities.
4. **[Resolved] Silent mismatch between `p_*` values and `modality_mask`:**
   - `ModalityScores` in `core/schemas.py` and `compute_probabilistic_or` now raise validation errors on any inconsistency between `p_*` and `modality_mask`.
5. **[Resolved] Unvalidated `weights`:**
   - `compute_probabilistic_or` now validates every weight lies in `(0, 1]` and rejects unknown modality keys.

## `services/gateway/router.py`

1. **[Resolved] `POST /api/v1/sandbox/callback` does not re-fuse with Tier-1 scores:**
   - `scan_inline` now stores Tier-1 `ModalityScores` keyed by `scan_id` (and passes `scan_id` into `investigate_url_task`), and `sandbox_callback` merges Tier-1 scores with DOM results and calls `fuse_modalities(..., tier=2)`.
2. **[Resolved] Unreachable sandbox page returns hardcoded `p_fused = 0.40` (and inconsistent status):**
   - Unreachable callbacks now re-fuse with `m_dom=0`: preserving real Tier-1 fused risk (`FLAG`) when Tier-1 scores exist, or returning `VerdictStatus.NO_EVIDENCE` (`p_fused=None`) when standalone.
3. **[Resolved] Callback verdict omits `modality_scores`:**
   - `sandbox_callback` now populates `modality_scores` via `fuse_modalities`.
4. **[Partially Resolved] Inline scan empty-email handling & Tier-1 engine integration:**
   - Empty emails (`subject` and `body_plain` both blank) now set `m_email=0` / `p_email=None` and route to `NO_EVIDENCE` when no URLs are present.
   - `router.py` now automatically loads `DistilBertTextEngine`, `LexicalURLEngine`, and `meta_fusion.json` from `MODEL_REGISTRY_PATH` when implemented/present, falling back cleanly to heuristic stubs and Probabilistic-OR until Vignesh (`text_engine.py`), Shaurya (`url_engine.py`), and paired evaluation data are ready.
5. **[Resolved] Non-routable `callback_url` from gateway host binding:**
   - Added `GATEWAY_CALLBACK_BASE_URL` setting (set to `http://gateway:8000` in `docker-compose.yml`) and fallback from wildcard hosts (`0.0.0.0`, `::`) to `127.0.0.1`.
