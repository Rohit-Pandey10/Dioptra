"""DOM structural feature scorer with LightGBM and calibrated rule-based fallback."""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


class DOMScorer:
    """Scorer for webpage DOM structural indicators with LightGBM and deterministic fallback."""

    def __init__(self, model_path: str | None = None) -> None:
        """Initialize DOM scorer with model path or prepare rule-based fallback."""
        self.model_path = model_path
        self._model = None
        self._is_loaded = False
        if model_path and os.path.exists(model_path):
            try:
                self.load_model()
            except Exception as e:
                logger.warning(
                    "Failed to load LightGBM model from %s: %s. Using fallback.", model_path, e
                )

    def load_model(self) -> None:
        """Load trained LightGBM booster from disk."""
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(f"LightGBM model weights not found at: {self.model_path}")

        try:
            import lightgbm as lgb

            self._model = lgb.Booster(model_file=self.model_path)
            self._is_loaded = True
        except ImportError:
            logger.warning("lightgbm package is not installed; falling back to rule-based scorer.")
            self._is_loaded = False

    def score_dom(self, dom_features: dict[str, Any]) -> float:
        """Compute phishing probability P_dom from extracted DOM indicators.

        Uses LightGBM model when available; otherwise falls back to calibrated
        heuristic rules (password on foreign domain, mismatch anchors, hidden forms).

        Args:
            dom_features: Extracted DOM structural features or SandboxResult dom_features dict.

        Returns:
            Float probability in [0.0, 1.0].
        """
        if not dom_features:
            return 0.0

        # If model is loaded, predict using LightGBM
        if self._is_loaded and self._model is not None:
            try:
                # Expects feature array matching trained signature
                feature_vector = [
                    float(dom_features.get("has_password_input", False)),
                    float(dom_features.get("password_input_count", 0)),
                    float(len(dom_features.get("external_form_actions", []))),
                    float(len(dom_features.get("anchor_domain_mismatches", []))),
                    float(dom_features.get("total_forms", 0)),
                    float(dom_features.get("total_anchors", 0)),
                ]
                preds = self._model.predict([feature_vector])
                return float(preds[0])
            except Exception as exc:
                logger.warning(
                    "LightGBM prediction failed (%s); reverting to rule-based fallback.", exc
                )

        # Calibrated rule-based fallback
        return self._rule_based_fallback(dom_features)

    def _rule_based_fallback(self, dom_features: dict[str, Any]) -> float:
        """Calibrated heuristic scoring when model weights are not present."""
        has_password = bool(dom_features.get("has_password_input", False))
        external_forms = dom_features.get("external_form_actions", [])
        has_external_form = len(external_forms) > 0
        anchor_mismatches = dom_features.get("anchor_domain_mismatches", [])
        mismatch_count = len(anchor_mismatches)

        # Baseline benign prior
        score = 0.05

        # Password input indicator
        if has_password:
            score += 0.25

        # External form action indicator
        if has_external_form:
            score += 0.20

        # High risk synergy: credential harvesting on foreign domain
        if has_password and has_external_form:
            score += 0.35

        # Anchor text vs destination domain mismatch
        if mismatch_count > 0:
            score += min(0.30, 0.15 * mismatch_count)

        # Clamp into valid probability range [0.0, 1.0]
        return float(max(0.0, min(1.0, round(score, 4))))
