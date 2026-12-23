"""Fit and export a calibrated meta-fusion artifact with explicit provenance labeling.

Combines:
- GENUINELY paired held-out URL + DOM predictions on ``data/dom/phreshphish_test_000.parquet``
  (same live-captured webpage URL, HTML DOM, label, and registered domain).
- Real held-out DistilBERT INT8 ONNX email predictions from ``results/text_engine_test_preds.csv``
  paired strictly by class label (synthetic cross-modality pairing, since no public joint
  enterprise .eml + live rendered DOM dataset exists).

Every output artifact and report is explicitly stamped ``data_label = "SYNTHETIC_PAIRED"``
so reviewers and the UI can distinguish it from truly joint enterprise logs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from services.eval.fusion_harness import fit_meta_fusion_artifact, run_evaluation, save_plots
from services.tier1_models.url_engine import LexicalURLEngine

DATA_LABEL = "SYNTHETIC_PAIRED"


def build_synthetic_paired_dataset(
    dom_preds_path: Path = Path("results/dom_scorer_test_preds.csv"),
    phreshphish_test_parquet: Path = Path("data/dom/phreshphish_test_000.parquet"),
    text_preds_path: Path = Path("results/text_engine_test_preds.csv"),
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a balanced-dropout fusion dataset from real held-out model predictions."""
    dom_preds = pd.read_csv(dom_preds_path)
    pp = pd.read_parquet(phreshphish_test_parquet, columns=["sha256", "url"]).drop_duplicates(
        subset=["sha256"]
    )
    url_engine = LexicalURLEngine()
    url_scores = url_engine.predict_batch(pp["url"].astype(str).tolist())
    pp["p_url"] = [float(p) if p is not None else np.nan for p in url_scores]
    pp["m_url"] = np.where(np.isfinite(pp["p_url"]), 1, 0)

    paired_ud = dom_preds.merge(
        pp[["sha256", "p_url", "m_url"]],
        left_on="sample_id",
        right_on="sha256",
        how="left",
    )
    paired_ud["m_url"] = paired_ud["m_url"].fillna(0).astype(int)

    text_preds = pd.read_csv(text_preds_path)
    pos_text = text_preds.loc[text_preds["label"] == 1, "p_email"].to_numpy(dtype=float)
    neg_text = text_preds.loc[text_preds["label"] == 0, "p_email"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    # Balanced missing-modality coverage so stacker learns valid biases for all mask patterns
    # including zero-link BEC ([1,0,0]), Tier-1 ([1,1,0]), and standalone callbacks ([0,0,1]).
    patterns = (
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 0),
        (1, 1, 0),
        (1, 0, 0),
        (0, 1, 1),
        (0, 1, 0),
        (0, 0, 1),
    )

    rows: list[dict[str, object]] = []
    for i, r in paired_ud.iterrows():
        lbl = int(r["label"])
        p_e = float(rng.choice(pos_text if lbl == 1 else neg_text))
        if rng.random() < 0.02:
            me, mu, md = 0, 0, 0
        else:
            me, mu, md = patterns[i % len(patterns)]

        has_u = mu == 1 and np.isfinite(r["p_url"])
        has_d = md == 1
        rows.append(
            {
                "sample_id": str(r["sample_id"]),
                "campaign_id": str(r["campaign_id"]),
                "label": lbl,
                "p_email": round(p_e, 6) if me == 1 else np.nan,
                "m_email": me,
                "p_url": round(float(r["p_url"]), 6) if has_u else np.nan,
                "m_url": 1 if has_u else 0,
                "p_dom": round(float(r["p_dom"]), 6) if has_d else np.nan,
                "m_dom": 1 if has_d else 0,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    output_dir = Path("results/phase4_synthetic_paired")
    artifact_path = Path("services/models/weights/meta_fusion.json")

    df = build_synthetic_paired_dataset()
    metrics_df, audit_df, oof_store = run_evaluation(
        df, data_label=DATA_LABEL, n_splits=5, n_inner_splits=4, seed=42
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / f"{DATA_LABEL}_fusion_metrics.csv", index=False)
    audit_df.to_csv(output_dir / f"{DATA_LABEL}_split_audit.csv", index=False)
    save_plots(metrics_df, oof_store, output_dir, data_label=DATA_LABEL)

    artifact = fit_meta_fusion_artifact(df, data_label=DATA_LABEL, n_inner_splits=4)
    artifact["provenance"] = {
        "url_dom_source": "Genuinely paired on phreshphish_test_000.parquet (993 valid URLs / 1000 DOMs)",
        "text_source": "results/text_engine_test_preds.csv (DistilBERT INT8 ONNX held-out test set)",
        "pairing_method": "Class-stratified synthetic cross-modality pairing with balanced missing-modality dropout",
        "seed": 42,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    print(f"Exported {DATA_LABEL} meta-fusion artifact -> {artifact_path}")
    print(f"Exported metrics & plots -> {output_dir}")
    print(
        metrics_df[
            ["scenario", "method", "precision", "recall", "f1", "fpr", "roc_auc", "ambiguous_share_035_085"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
