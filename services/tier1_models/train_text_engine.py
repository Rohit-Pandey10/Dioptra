"""Training, calibration, and INT8 ONNX export pipeline for Dioptra Tier 1A (Email Text NLP).

Assigned Subsystem Focus: Vignesh Nair (C177).
Target: Sub-45 ms CPU inference using INT8 quantized DistilBERT/RoBERTa via ONNX Runtime.

Usage:
    python -m services.tier1_models.train_text_engine \
        --data-path data/emails.csv \
        --output-dir services/models/weights/text_engine \
        --model-name distilbert-base-uncased \
        --epochs 3 \
        --export-predictions results/text_engine_test_preds.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("dioptra.train_text_engine")

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_OUTPUT_DIR = "services/models/weights/text_engine"
TEXT_SLA_MS = 45.0


@dataclass
class TrainConfig:
    """Hyperparameters and paths for training the Tier 1A email text model."""

    data_path: str
    output_dir: str = DEFAULT_OUTPUT_DIR
    model_name: str = DEFAULT_MODEL_NAME
    text_col: str | None = None
    subject_col: str | None = None
    label_col: str = "label"
    campaign_col: str | None = "campaign_id"
    sample_id_col: str | None = "sample_id"
    max_length: int = 256
    batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42
    use_fp16: bool = True
    benchmark_runs: int = 100
    export_predictions: str | None = None
    keep_fp32_onnx: bool = False


def format_email_text(text: str, subject: str = "") -> str:
    """Format email subject and body consistently for both training and inference."""
    clean_subject = (subject or "").strip()
    clean_body = (text or "").strip()
    if clean_subject and clean_body:
        return f"Subject: {clean_subject}\n\n{clean_body}"
    if clean_subject:
        return f"Subject: {clean_subject}"
    return clean_body


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_ml_dependencies() -> None:
    missing: list[str] = []
    for pkg in ("numpy", "pandas", "sklearn", "torch", "transformers", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(
            f"Missing required ML dependencies: {', '.join(missing)}. "
            'Install them with: pip install -e ".[ml,eval]"'
        )


def load_email_dataset(config: TrainConfig):
    """Load CSV or JSONL email dataset and normalize columns."""
    import pandas as pd

    path = Path(config.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        df = pd.read_json(path, lines=True)
    elif path.suffix.lower() == ".json":
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    # Resolve text column
    text_col = config.text_col
    if text_col is None:
        for candidate in ("body_plain", "body", "text", "email_text", "content"):
            if candidate in df.columns:
                text_col = candidate
                break
    if text_col is None or text_col not in df.columns:
        raise ValueError(
            "Could not find email body column. Pass --text-col explicitly "
            f"(available columns: {list(df.columns)})."
        )

    # Resolve subject column (optional)
    subject_col = config.subject_col
    if subject_col is None and "subject" in df.columns:
        subject_col = "subject"

    if config.label_col not in df.columns:
        raise ValueError(
            f"Label column '{config.label_col}' not found in dataset "
            f"(available columns: {list(df.columns)})."
        )

    normalized = pd.DataFrame()
    if config.sample_id_col and config.sample_id_col in df.columns:
        normalized["sample_id"] = df[config.sample_id_col].astype(str)
    else:
        normalized["sample_id"] = [f"email_{idx}" for idx in range(len(df))]

    if config.campaign_col and config.campaign_col in df.columns:
        normalized["campaign_id"] = df[config.campaign_col].fillna("unknown").astype(str)
    else:
        normalized["campaign_id"] = ""

    normalized["subject"] = df[subject_col].fillna("").astype(str) if subject_col else ""
    normalized["body"] = df[text_col].fillna("").astype(str)
    normalized["combined_text"] = [
        format_email_text(body, subj)
        for body, subj in zip(normalized["body"], normalized["subject"], strict=True)
    ]
    normalized["m_email"] = (normalized["combined_text"].str.len() > 0).astype(int)

    labels = pd.to_numeric(df[config.label_col], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Label column must contain only binary values 0 (benign) and 1 (phishing).")
    normalized["label"] = labels.astype(int)

    return normalized


def split_dataset(df, config: TrainConfig):
    """Split dataset into train/val/test without campaign leakage when campaign_id is present."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    has_campaigns = (df["campaign_id"] != "").any() and df["campaign_id"].nunique() >= 3
    holdout_ratio = config.val_size + config.test_size
    if not (0.0 < holdout_ratio < 0.8):
        raise ValueError("val_size + test_size must be between 0 and 0.8.")

    if has_campaigns:
        LOGGER.info(
            "Using campaign-grouped split (%d unique campaigns) to prevent leakage.",
            df["campaign_id"].nunique(),
        )
        gss_outer = GroupShuffleSplit(
            n_splits=1, test_size=holdout_ratio, random_state=config.seed
        )
        train_idx, holdout_idx = next(gss_outer.split(df, df["label"], groups=df["campaign_id"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        holdout_df = df.iloc[holdout_idx].reset_index(drop=True)

        rel_test = config.test_size / holdout_ratio
        gss_inner = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=config.seed + 1)
        val_idx, test_idx = next(
            gss_inner.split(holdout_df, holdout_df["label"], groups=holdout_df["campaign_id"])
        )
        val_df = holdout_df.iloc[val_idx].reset_index(drop=True)
        test_df = holdout_df.iloc[test_idx].reset_index(drop=True)
    else:
        LOGGER.info("No campaign_id column with >=3 groups found; using stratified random split.")
        train_df, holdout_df = train_test_split(
            df,
            test_size=holdout_ratio,
            stratify=df["label"],
            random_state=config.seed,
        )
        rel_test = config.test_size / holdout_ratio
        val_df, test_df = train_test_split(
            holdout_df,
            test_size=rel_test,
            stratify=holdout_df["label"],
            random_state=config.seed + 1,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    return train_df, val_df, test_df


def _build_dataloader(texts: list[str], labels: list[int], tokenizer, max_length: int, batch_size: int, shuffle: bool):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class EmailDataset(Dataset):
        def __init__(self, items: list[str], targets: list[int]) -> None:
            self.items = items
            self.targets = targets

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {"text": self.items[idx], "label": self.targets[idx]}

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        char_cap = max_length * 10
        encoded = tokenizer(
            [row["text"][:char_cap] for row in batch],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        return encoded

    return DataLoader(
        EmailDataset(texts, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )


def _predict_logits_torch(model, dataloader, device) -> tuple[Any, Any]:
    import numpy as np
    import torch

    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").numpy()
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            all_logits.append(outputs.logits.detach().cpu().numpy())
            all_labels.append(labels)

    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def fit_temperature_scaling(val_logits, val_labels) -> float:
    """Fit a scalar temperature T > 0 on validation logits to minimize NLL."""
    import torch
    import torch.nn as nn

    logits_tensor = torch.tensor(val_logits, dtype=torch.float32)
    labels_tensor = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))

    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(logits_tensor / temp, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
    LOGGER.info("Fitted calibration temperature T = %.4f", temperature)
    return temperature


def logits_to_phishing_probs(logits, temperature: float = 1.0):
    """Apply temperature-scaled softmax and return phishing class (index 1) probabilities."""
    import numpy as np

    scaled = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return np.clip(probs[:, 1], 0.0, 1.0)


def compute_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    import numpy as np

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary classification and calibration metrics."""
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    has_both_classes = len(set(y_true_arr.tolist())) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr))
        if has_both_classes
        else float("nan"),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "ece": compute_ece(y_true_arr, y_prob_arr),
    }


def export_and_quantize_onnx(model, tokenizer, output_dir: Path, max_length: int, keep_fp32: bool) -> Path:
    """Export PyTorch transformer to ONNX and apply dynamic INT8 quantization."""
    import inspect

    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_cpu = model.to("cpu")
    model_cpu.eval()

    dummy = tokenizer(
        "Subject: Verify your account\n\nPlease confirm your login credentials immediately.",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=min(max_length, 64),
    )

    has_token_type_ids = "token_type_ids" in dummy
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }
    dummy_inputs: tuple[Any, ...] = (dummy["input_ids"], dummy["attention_mask"])

    class _OnnxLogitsWrapper(nn.Module):
        def __init__(self, inner: nn.Module, use_token_type_ids: bool) -> None:
            super().__init__()
            self.inner = inner
            self.use_token_type_ids = use_token_type_ids

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self.use_token_type_ids and token_type_ids is not None:
                return self.inner(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    if has_token_type_ids:
        input_names.append("token_type_ids")
        dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}
        dummy_inputs = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])

    wrapper = _OnnxLogitsWrapper(model_cpu, use_token_type_ids=has_token_type_ids)
    wrapper.eval()

    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / "model_int8.onnx"

    LOGGER.info("Exporting FP32 ONNX model to %s ...", fp32_path)
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy_inputs, str(fp32_path), **export_kwargs)

    LOGGER.info("Quantizing ONNX model to INT8 at %s ...", int8_path)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    if not keep_fp32 and fp32_path.exists():
        fp32_path.unlink()

    return int8_path


def evaluate_and_benchmark_onnx(
    onnx_path: Path,
    tokenizer,
    texts: list[str],
    labels: list[int],
    max_length: int,
    temperature: float,
    benchmark_runs: int,
) -> tuple[Any, dict[str, float], dict[str, float]]:
    """Run test evaluation and single-email latency benchmark on the INT8 ONNX model."""
    import numpy as np
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    session_inputs = {inp.name for inp in session.get_inputs()}

    all_logits: list[np.ndarray] = []
    batch_size = 32
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        ort_inputs = {
            name: enc[name].astype(np.int64) for name in session_inputs if name in enc
        }
        logits = session.run(["logits"], ort_inputs)[0]
        all_logits.append(logits)

    logits_arr = np.concatenate(all_logits, axis=0)
    probs = logits_to_phishing_probs(logits_arr, temperature=temperature)
    metrics = compute_metrics(labels, probs)

    # Single-email latency benchmark (including tokenization)
    sample_texts = texts[: max(1, min(len(texts), benchmark_runs))]
    # Warmup
    for warmup_text in sample_texts[:5]:
        enc = tokenizer(
            warmup_text,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        ort_inputs = {
            name: enc[name].astype(np.int64) for name in session_inputs if name in enc
        }
        session.run(["logits"], ort_inputs)

    latencies_ms: list[float] = []
    for idx in range(benchmark_runs):
        sample = sample_texts[idx % len(sample_texts)]
        t0 = time.perf_counter()
        enc = tokenizer(
            sample,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        ort_inputs = {
            name: enc[name].astype(np.int64) for name in session_inputs if name in enc
        }
        session.run(["logits"], ort_inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latency_stats = {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "mean_ms": float(np.mean(latencies_ms)),
        "sla_target_ms": TEXT_SLA_MS,
        "meets_sla_p95": bool(np.percentile(latencies_ms, 95) <= TEXT_SLA_MS),
    }

    return probs, metrics, latency_stats


def train(config: TrainConfig) -> dict[str, Any]:
    """Run full fine-tuning, calibration, ONNX INT8 export, and evaluation."""
    _require_ml_dependencies()

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    _set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_email_dataset(config)
    train_df, val_df, test_df = split_dataset(df, config)
    LOGGER.info(
        "Split sizes -> train: %d (pos=%.2f%%), val: %d (pos=%.2f%%), test: %d (pos=%.2f%%)",
        len(train_df),
        100.0 * train_df["label"].mean(),
        len(val_df),
        100.0 * val_df["label"].mean(),
        len(test_df),
        100.0 * test_df["label"].mean(),
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=2,
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model.to(device)
    LOGGER.info("Training %s on %s", config.model_name, device)

    train_loader = _build_dataloader(
        train_df["combined_text"].tolist(),
        train_df["label"].tolist(),
        tokenizer,
        config.max_length,
        config.batch_size,
        shuffle=True,
    )
    val_loader = _build_dataloader(
        val_df["combined_text"].tolist(),
        val_df["label"].tolist(),
        tokenizer,
        config.max_length,
        config.eval_batch_size,
        shuffle=False,
    )
    test_loader = _build_dataloader(
        test_df["combined_text"].tolist(),
        test_df["label"].tolist(),
        tokenizer,
        config.max_length,
        config.eval_batch_size,
        shuffle=False,
    )

    # Inverse-frequency class weights computed strictly on training split
    class_counts = np.bincount(train_df["label"].to_numpy(), minlength=2).astype(float)
    class_counts = np.maximum(class_counts, 1.0)
    class_weights = torch.tensor(
        class_counts.sum() / (2.0 * class_counts),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = config.use_fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        epoch_start = time.perf_counter()
        num_steps = len(train_loader)
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast("cuda", enabled=True):
                    outputs = model(**inputs)
                    loss = criterion(outputs.logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.item())

            if step == 1 or step % 50 == 0 or step == num_steps:
                elapsed = time.perf_counter() - epoch_start
                LOGGER.info(
                    "Epoch %d/%d | step %d/%d | loss=%.4f | elapsed=%.1fs",
                    epoch,
                    config.epochs,
                    step,
                    num_steps,
                    running_loss / step,
                    elapsed,
                )

        val_logits, val_labels = _predict_logits_torch(model, val_loader, device)
        val_probs = logits_to_phishing_probs(val_logits, temperature=1.0)
        val_metrics = compute_metrics(val_labels, val_probs)
        selection_metric = (
            val_metrics["roc_auc"]
            if not np.isnan(val_metrics["roc_auc"])
            else val_metrics["f1"]
        )
        LOGGER.info(
            "Epoch %d/%d | train_loss=%.4f | val_roc_auc=%.4f | val_pr_auc=%.4f | val_f1=%.4f",
            epoch,
            config.epochs,
            running_loss / max(1, len(train_loader)),
            val_metrics["roc_auc"],
            val_metrics["pr_auc"],
            val_metrics["f1"],
        )

        if selection_metric > best_score:
            best_score = selection_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Fit temperature scaling on validation logits
    val_logits, val_labels = _predict_logits_torch(model, val_loader, device)
    temperature = fit_temperature_scaling(val_logits, val_labels)
    val_calibrated_metrics = compute_metrics(
        val_labels, logits_to_phishing_probs(val_logits, temperature=temperature)
    )

    # Evaluate PyTorch FP32 on test set
    test_logits_pt, test_labels = _predict_logits_torch(model, test_loader, device)
    test_probs_pt = logits_to_phishing_probs(test_logits_pt, temperature=temperature)
    test_metrics_pt = compute_metrics(test_labels, test_probs_pt)

    # Save tokenizer + HuggingFace checkpoint (useful for attention extraction)
    tokenizer_dir = output_dir / "tokenizer"
    hf_dir = output_dir / "hf_checkpoint"
    tokenizer.save_pretrained(str(tokenizer_dir))
    model.save_pretrained(str(hf_dir))

    # Export and quantize to INT8 ONNX
    int8_onnx_path = export_and_quantize_onnx(
        model=model,
        tokenizer=tokenizer,
        output_dir=output_dir,
        max_length=config.max_length,
        keep_fp32=config.keep_fp32_onnx,
    )

    # Evaluate and benchmark INT8 ONNX on CPU
    test_probs_onnx, test_metrics_onnx, latency_stats = evaluate_and_benchmark_onnx(
        onnx_path=int8_onnx_path,
        tokenizer=tokenizer,
        texts=test_df["combined_text"].tolist(),
        labels=test_df["label"].tolist(),
        max_length=config.max_length,
        temperature=temperature,
        benchmark_runs=config.benchmark_runs,
    )

    # Persist calibration metadata for DistilBertTextEngine
    calibration_payload = {
        "model_name": config.model_name,
        "onnx_model": int8_onnx_path.name,
        "tokenizer_dir": tokenizer_dir.name,
        "hf_checkpoint_dir": hf_dir.name,
        "max_length": config.max_length,
        "temperature": temperature,
    }
    (output_dir / "calibration.json").write_text(
        json.dumps(calibration_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "config": asdict(config),
        "splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "temperature": temperature,
        "val_metrics_calibrated": val_calibrated_metrics,
        "test_metrics_pytorch_fp32": test_metrics_pt,
        "test_metrics_onnx_int8": test_metrics_onnx,
        "onnx_cpu_latency": latency_stats,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export test predictions in fusion_harness.py schema if requested
    if config.export_predictions:
        preds_path = Path(config.export_predictions)
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        preds_df = pd.DataFrame(
            {
                "sample_id": test_df["sample_id"],
                "campaign_id": test_df["campaign_id"].replace("", "unassigned"),
                "label": test_df["label"],
                "p_email": np.where(test_df["m_email"] == 1, test_probs_onnx, np.nan),
                "m_email": test_df["m_email"],
            }
        )
        preds_df.to_csv(preds_path, index=False)
        LOGGER.info("Saved paired test predictions to %s", preds_path)

    LOGGER.info(
        "Done! INT8 ONNX test ROC-AUC=%.4f, F1=%.4f, ECE=%.4f | CPU latency p50=%.2f ms, p95=%.2f ms (SLA <= %.1f ms)",
        test_metrics_onnx["roc_auc"],
        test_metrics_onnx["f1"],
        test_metrics_onnx["ece"],
        latency_stats["p50_ms"],
        latency_stats["p95_ms"],
        TEXT_SLA_MS,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, calibrate, and export Dioptra's Tier 1A email text NLP model to INT8 ONNX."
    )
    parser.add_argument("--data-path", required=True, help="Path to CSV or JSONL email dataset.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save ONNX model, tokenizer, and metrics (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"HuggingFace backbone model name (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument("--text-col", default=None, help="Email body column name (auto-detected if omitted).")
    parser.add_argument("--subject-col", default=None, help="Email subject column name (auto-detected if omitted).")
    parser.add_argument("--label-col", default="label", help="Binary label column (0=benign, 1=phishing).")
    parser.add_argument("--campaign-col", default="campaign_id", help="Campaign ID column for leak-free splits.")
    parser.add_argument("--sample-id-col", default="sample_id", help="Sample ID column for paired evaluation.")
    parser.add_argument("--max-length", type=int, default=256, help="Max token length (default: 256).")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Eval batch size (default: 32).")
    parser.add_argument("--epochs", type=int, default=3, help="Number of fine-tuning epochs (default: 3).")
    parser.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate (default: 2e-5).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="LR warmup ratio (default: 0.1).")
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation split fraction (default: 0.15).")
    parser.add_argument("--test-size", type=float, default=0.15, help="Test split fraction (default: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--no-fp16", action="store_true", help="Disable CUDA FP16 mixed precision.")
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=100,
        help="Number of single-email CPU ONNX runs for latency benchmark (default: 100).",
    )
    parser.add_argument(
        "--export-predictions",
        default=None,
        help="Optional CSV path to save test p_email/m_email predictions for fusion_harness.py.",
    )
    parser.add_argument(
        "--keep-fp32-onnx",
        action="store_true",
        help="Keep the intermediate FP32 ONNX file alongside model_int8.onnx.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        text_col=args.text_col,
        subject_col=args.subject_col,
        label_col=args.label_col,
        campaign_col=args.campaign_col,
        sample_id_col=args.sample_id_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        use_fp16=not args.no_fp16,
        benchmark_runs=args.benchmark_runs,
        export_predictions=args.export_predictions,
        keep_fp32_onnx=args.keep_fp32_onnx,
    )
    train(config)


if __name__ == "__main__":
    main()
