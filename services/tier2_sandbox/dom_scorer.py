"""DOM structural feature scorer with LightGBM and rule-based fallback."""

from typing import Any


class DOMScorer:
    """LightGBM classifier for webpage DOM structure with deterministic fallback."""

    def __init__(self, model_path: str | None = None) -> None:
        """Initialize DOM scorer with model weights or prepare rule-based fallback."""
        self.model_path = model_path
        self._is_loaded = False

    def load_model(self) -> None:
        """Load trained LightGBM booster from disk."""
        raise NotImplementedError("DOMScorer.load_model is not yet implemented.")

    def score_dom(self, dom_features: dict[str, Any]) -> float:
        """Compute phishing probability P_dom from extracted DOM indicators.

        Uses LightGBM model when available; otherwise falls back to calibrated
        heuristic rules (password on foreign domain, mismatch anchors, hidden forms).

        Args:
            dom_features: Extracted DOM structural features.

        Returns:
            Float probability in [0.0, 1.0].
        """
        raise NotImplementedError("DOMScorer.score_dom is not yet implemented.")
