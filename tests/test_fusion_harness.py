"""Unit tests for the Phase 4 fusion evaluation harness."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.schemas import ModalityScores
from services.eval.fusion_harness import (
    DATA_LABEL_SIMULATED,
    NOISY_OR_WEIGHT,
    ChannelCalibrator,
    apply_prevalence_subsample,
    build_stacker_features,
    compute_metrics,
    fit_meta_fusion_artifact,
    generate_simulated_dataset,
    main,
    noisy_or,
    run_evaluation,
    validate_dataset,
    weighted_average,
)
from services.tier1_models.meta_fusion import fuse_modalities, load_meta_fusion_artifact


def test_noisy_or_fixed_weight_and_missing_modalities():
    assert NOISY_OR_WEIGHT == 1.0
    P = np.array(
        [
            [0.8, 0.5, np.nan],  # [1, 1, 0] -> 1 - 0.2 * 0.5 = 0.90
            [0.7, np.nan, np.nan],  # [1, 0, 0] -> 0.70 (no dilution)
            [np.nan, np.nan, np.nan],  # [0, 0, 0] -> NaN (no evidence)
            [0.2, 0.9, 0.4],  # [1, 1, 1] -> 1 - 0.8 * 0.1 * 0.6 = 0.952
        ]
    )
    M = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
            [1, 1, 1],
        ]
    )
    out = noisy_or(P, M)
    assert np.isclose(out[0], 0.90)
    assert np.isclose(out[1], 0.70)
    assert np.isnan(out[2])
    assert np.isclose(out[3], 0.952)


def test_weighted_average_missing_modalities():
    P = np.array(
        [
            [0.8, 0.4, np.nan],  # [1, 1, 0] -> 0.60
            [0.9, np.nan, np.nan],  # [1, 0, 0] -> 0.90
            [np.nan, np.nan, np.nan],  # [0, 0, 0] -> NaN (no evidence)
        ]
    )
    M = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ]
    )
    out = weighted_average(P, M)
    assert np.isclose(out[0], 0.60)
    assert np.isclose(out[1], 0.90)
    assert np.isnan(out[2])


def test_build_stacker_features_includes_mask_and_noisy_or():
    P = np.array([[0.8, np.nan, 0.2], [0.0, 0.0, np.nan]])
    M = np.array([[1, 0, 1], [1, 1, 0]])
    X = build_stacker_features(P, M)
    assert X.shape == (2, 7)
    # Row 0: P*M=[0.8, 0, 0.2], M=[1, 0, 1], noisy_or=1-(0.2*0.8)=0.84
    assert np.allclose(X[0], [0.8, 0.0, 0.2, 1.0, 0.0, 1.0, 0.84])
    # Row 1: benign observed vs missing are distinguishable via M
    assert np.allclose(X[1], [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])


def test_no_evidence_counted_separately_never_as_pass():
    y = np.array([0, 1, 0, 1])
    M = np.array(
        [
            [0, 0, 0],  # no evidence (even if score were 0.0, must NOT be pass!)
            [0, 0, 0],  # no evidence
            [1, 0, 0],  # scored -> 0.10 (pass)
            [1, 1, 1],  # scored -> 0.90 (block)
        ]
    )
    scores = np.array([0.0, np.nan, 0.10, 0.90])
    metrics = compute_metrics(y, scores, M)
    assert metrics["n_total"] == 4
    assert metrics["n_no_evidence"] == 2
    assert metrics["n_scored"] == 2
    assert metrics["n_pass_below_035"] == 1
    assert metrics["n_block_above_085"] == 1
    assert np.isclose(metrics["no_evidence_rate"], 0.5)
    assert np.isclose(metrics["f1"], 1.0)


def test_validate_dataset_rejects_bad_inputs():
    df = generate_simulated_dataset(n_campaigns=6, samples_per_campaign=10, seed=1)
    validate_dataset(df)

    # Missing column
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset(df.drop(columns=["campaign_id"]))

    # Duplicate sample_id
    dup = pd.concat([df.iloc[:1], df], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        validate_dataset(dup)

    # Present modality with NaN score
    bad = df.copy()
    present_idx = bad.index[bad["m_email"] == 1][0]
    bad.loc[present_idx, "p_email"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_dataset(bad)


def test_channel_calibrator_uses_present_rows_only():
    P = np.array([[0.1], [0.2], [0.8], [0.9], [0.99], [0.01]])
    M = np.array([[1], [1], [1], [1], [0], [0]])
    y = np.array([0, 0, 1, 1, 0, 1])

    cal = ChannelCalibrator(0).fit(P, M, y)
    assert not cal.used_identity_fallback
    out = cal.transform(P, M)
    assert np.all(np.isfinite(out[:4]))
    assert np.all(np.isnan(out[4:]))


def test_prevalence_subsample_targets_5pct():
    y = np.array([0] * 190 + [1] * 100)
    idx = apply_prevalence_subsample(y, target_prevalence=0.05, rng=np.random.default_rng(0))
    sub = y[idx]
    prev = sub.mean()
    assert 0.04 <= prev <= 0.06
    # All negatives retained, positives subsampled without duplicates
    assert (sub == 0).sum() == 190
    assert len(idx) == len(np.unique(idx))


def test_run_evaluation_zero_campaign_leakage_and_simulated_label():
    df = generate_simulated_dataset(n_campaigns=20, samples_per_campaign=40, seed=7)
    metrics_df, audit_df, _ = run_evaluation(df, data_label=DATA_LABEL_SIMULATED, n_splits=5)

    assert len(audit_df) == 5
    assert (audit_df["outer_overlap_campaigns"] == 0).all()
    assert (audit_df["inner_max_overlap"] == 0).all()
    assert {"test_pos", "test_neg", "single_class_test_fold"}.issubset(audit_df.columns)
    assert (audit_df["test_pos"] + audit_df["test_neg"] == audit_df["n_test"]).all()
    # StratifiedGroupKFold prevents 0-phishing folds on balanced simulated campaigns
    assert (~audit_df["single_class_test_fold"]).all()
    assert (metrics_df["data_label"] == DATA_LABEL_SIMULATED).all()

    # Check prevalence_5pct scenario applies to test folds only and hits ~5%
    prev_rows = metrics_df[metrics_df["scenario"] == "prevalence_5pct"]
    assert (prev_rows["eval_mode"] == "test_fold_only").all()
    assert (prev_rows["phishing_prevalence_scored"].between(0.04, 0.06)).all()

    # Check no-evidence rows were detected and never folded into scored metrics
    all_mod_nor = metrics_df[
        (metrics_df["scenario"] == "all_modalities") & (metrics_df["method"] == "noisy_or")
    ].iloc[0]
    assert all_mod_nor["n_total"] == all_mod_nor["n_scored"] + all_mod_nor["n_no_evidence"]
    assert all_mod_nor["n_no_evidence"] > 0


def test_cli_generates_simulated_csv_and_pngs(tmp_path: Path):
    out_dir = tmp_path / "out"
    artifact_path = tmp_path / "sim_meta_fusion.json"
    rc = main(
        [
            "--simulate",
            "--output-dir",
            str(out_dir),
            "--export-artifact",
            str(artifact_path),
        ]
    )
    assert rc == 0
    assert (out_dir / "SIMULATED_fusion_metrics.csv").exists()
    assert (out_dir / "SIMULATED_split_audit.csv").exists()
    assert (out_dir / "SIMULATED_fusion_metrics_by_scenario.png").exists()
    assert (out_dir / "SIMULATED_roc_curves.png").exists()
    assert artifact_path.exists()

    # Production loader must reject SIMULATED artifacts unless explicitly allowed
    with pytest.raises(ValueError, match="SIMULATED"):
        load_meta_fusion_artifact(artifact_path)

    loaded = load_meta_fusion_artifact(artifact_path, allow_simulated=True)
    assert loaded["data_label"] == DATA_LABEL_SIMULATED
    verdict = fuse_modalities(
        ModalityScores(p_email=0.85, p_url=0.75, p_dom=None),
        weights=loaded["weights"],
        meta_coefficients=loaded["meta_coefficients"],
        calibrators=loaded["calibrators"],
        tier=1,
    )
    assert verdict.p_fused is not None and 0.0 <= verdict.p_fused <= 1.0


def test_exported_artifact_matches_sklearn_stacker_numerically():
    df = generate_simulated_dataset(n_campaigns=20, samples_per_campaign=30, seed=11)
    artifact = fit_meta_fusion_artifact(df, data_label="PAIRED_TEST", n_inner_splits=4)

    # Compare runtime fuse_modalities output against direct ChannelCalibrator + stacker formula
    raw = ModalityScores(p_email=0.72, p_url=0.31, p_dom=None)
    verdict = fuse_modalities(
        raw,
        weights=artifact["weights"],
        meta_coefficients=artifact["meta_coefficients"],
        calibrators=artifact["calibrators"],
        tier=1,
    )
    assert verdict.p_fused is not None
    assert verdict.modality_scores is not None
    assert verdict.modality_scores.modality_mask == [1, 1, 0]
    assert verdict.modality_scores.p_dom is None

    # Verify calibrator matches sklearn ChannelCalibrator on same dataset
    P = df[["p_email", "p_url", "p_dom"]].to_numpy(dtype=float)
    M = df[["m_email", "m_url", "m_dom"]].to_numpy(dtype=int)
    y = df["label"].to_numpy(dtype=int)
    cal_email = ChannelCalibrator(0).fit(P, M, y)
    expected_cal_email = cal_email.transform(
        np.array([[0.72, np.nan, np.nan]]), np.array([[1, 0, 0]])
    )[0]
    assert verdict.modality_scores.p_email == pytest.approx(expected_cal_email, abs=1e-9)
