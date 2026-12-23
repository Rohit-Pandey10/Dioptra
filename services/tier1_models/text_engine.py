"""Email body and subject NLP intent analysis engine (Tier 1A).

Assigned Subsystem Focus: Vignesh Nair (C177).
Target: Sub-45 ms CPU inference using INT8 quantized DistilBERT/RoBERTa via ONNX Runtime.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from services.tier1_models.train_text_engine import format_email_text, logits_to_phishing_probs

logger = logging.getLogger(__name__)


class DistilBertTextEngine:
    """Quantized DistilBERT transformer classifier with lazy self-attention extraction."""

    def __init__(self, model_path: str | None = None, tokenizer_path: str | None = None) -> None:
        """Initialize engine with ONNX model dir/file and optional tokenizer path."""
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self._is_loaded = False
        self._session: Any = None
        self._session_inputs: set[str] = set()
        self._tokenizer: Any = None
        self._hf_model: Any = None
        self._hf_checkpoint_dir: Path | None = None
        self._max_length: int = 256
        self._temperature: float = 1.0

    def _resolve_artifact_paths(self) -> tuple[Path, Path, Path | None, Path | None]:
        """Resolve ONNX model path, tokenizer dir, calibration JSON, and HF checkpoint dir.

        Accepts:
        - registry root (e.g. ``services/models/weights`` containing ``text_engine/``)
        - artifact dir (e.g. ``services/models/weights/text_engine``)
        - explicit ``.onnx`` file path
        """
        if not self.model_path:
            raise FileNotFoundError("DistilBertTextEngine model_path is not configured.")

        base = Path(self.model_path)
        if base.is_file() and base.suffix.lower() == ".onnx":
            artifact_dir = base.parent
            onnx_path = base
        elif (base / "text_engine").is_dir():
            artifact_dir = base / "text_engine"
            onnx_path = artifact_dir / "model_int8.onnx"
        else:
            artifact_dir = base
            onnx_path = artifact_dir / "model_int8.onnx"

        calibration_path = artifact_dir / "calibration.json"
        if calibration_path.is_file():
            cal = json.loads(calibration_path.read_text(encoding="utf-8"))
            if not base.is_file():
                onnx_path = artifact_dir / cal.get("onnx_model", "model_int8.onnx")
            tok_dir = (
                Path(self.tokenizer_path)
                if self.tokenizer_path
                else artifact_dir / cal.get("tokenizer_dir", "tokenizer")
            )
            hf_dir = artifact_dir / cal.get("hf_checkpoint_dir", "hf_checkpoint")
        else:
            calibration_path = None
            tok_dir = Path(self.tokenizer_path) if self.tokenizer_path else artifact_dir / "tokenizer"
            hf_dir = artifact_dir / "hf_checkpoint"

        return onnx_path, tok_dir, calibration_path, hf_dir if hf_dir.is_dir() else None

    def load_model(self) -> None:
        """Load quantized ONNX Runtime session, tokenizer, and calibration temperature."""
        onnx_path, tok_dir, calibration_path, hf_dir = self._resolve_artifact_paths()
        if not onnx_path.is_file():
            raise FileNotFoundError(f"ONNX text model not found at: {onnx_path}")
        if not tok_dir.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found at: {tok_dir}")

        import onnxruntime as ort
        from transformers import AutoTokenizer

        if calibration_path is not None and calibration_path.is_file():
            cal = json.loads(calibration_path.read_text(encoding="utf-8"))
            self._max_length = int(cal.get("max_length", 256))
            self._temperature = float(cal.get("temperature", 1.0))

        self._tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep single-threaded to avoid macOS OpenMP contention with LightGBM/PyTorch
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._session_inputs = {inp.name for inp in self._session.get_inputs()}
        self._hf_checkpoint_dir = hf_dir
        self._hf_model = None
        self._is_loaded = True
        logger.info(
            "Loaded INT8 ONNX text engine from %s (max_length=%d, T=%.4f)",
            onnx_path,
            self._max_length,
            self._temperature,
        )

    def _ensure_loaded(self) -> None:
        if not self._is_loaded or self._session is None or self._tokenizer is None:
            raise RuntimeError("DistilBertTextEngine is not loaded. Call load_model() first.")

    def predict_proba(self, text: str, subject: str = "") -> float:
        """Compute the calibrated phishing probability for email text via INT8 ONNX."""
        self._ensure_loaded()
        import numpy as np

        combined = format_email_text(text, subject)
        if not combined:
            return 0.0

        enc = self._tokenizer(
            combined,
            truncation=True,
            max_length=self._max_length,
            return_tensors="np",
        )
        ort_inputs = {
            name: enc[name].astype(np.int64)
            for name in self._session_inputs
            if name in enc
        }
        logits = self._session.run(["logits"], ort_inputs)[0]
        probs = logits_to_phishing_probs(logits, temperature=self._temperature)
        return float(probs[0])

    def extract_token_attentions(
        self,
        text: str,
        subject: str = "",
        top_k: int = 12,
    ) -> list[dict[str, Any]]:
        """Extract layer-averaged self-attention weights from the saved HF checkpoint."""
        self._ensure_loaded()
        combined = format_email_text(text, subject)
        if not combined:
            return []
        if self._hf_checkpoint_dir is None:
            raise FileNotFoundError(
                "HuggingFace checkpoint directory not found; cannot extract token attentions."
            )

        import torch
        from transformers import AutoModelForSequenceClassification

        if self._hf_model is None:
            self._hf_model = AutoModelForSequenceClassification.from_pretrained(
                str(self._hf_checkpoint_dir),
                attn_implementation="eager",
            )
            self._hf_model.eval()

        enc = self._tokenizer(
            combined,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = self._hf_model(**enc, output_attentions=True)

        attentions = outputs.attentions
        if not attentions:
            return []

        # Mean across layers and heads, take CLS (index 0) attention to all tokens
        stacked = torch.stack([layer[0] for layer in attentions], dim=0)  # (L, H, S, S)
        cls_attn = stacked.mean(dim=(0, 1))[0].cpu().tolist()
        tokens = self._tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

        special = set(self._tokenizer.all_special_tokens)
        scored = [
            {"token": tok, "attention": round(float(weight), 6)}
            for tok, weight in zip(tokens, cls_attn, strict=True)
            if tok not in special
        ]
        scored.sort(key=lambda item: item["attention"], reverse=True)
        return scored[:top_k]
