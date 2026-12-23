"""Unit and integration tests for Dioptra's LightGBM lexical URL engine and score exporter."""

from __future__ import annotations

import json
import socket
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.schemas import ModalityScores, ParsedEmail, VerdictStatus
from services.eval.export_url_scores import main as export_main
from services.eval.export_url_scores import (
    merge_url_scores_into_fusion_df,
    score_emails_dataframe,
)
from services.eval.fusion_harness import generate_simulated_dataset, validate_dataset
from services.tier1_models.meta_fusion import compute_probabilistic_or, fuse_modalities
from services.tier1_models.url_engine import (
    DEFAULT_MODEL_PATH,
    LexicalURLEngine,
    extract_registered_domain,
    parse_url_strict,
)


def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*args, **kwargs):
        raise AssertionError("URL engine must never make network or DNS calls!")

    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)


def test_feature_extraction_covers_all_required_lexical_signals(monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    engine = LexicalURLEngine(model_path=Path("__no_model_needed__"))

    # Complex suspicious URL exercising length, subdomains, @, punycode, hyphens, digits,
    # suspicious words, entropy, TLD-in-subdomain, suspicious TLD, query params, and port.
    url = (
        "https://user@login.paypal.com.xn--verify-8a.secure-update99.top:8443"
        "/auth/account/confirm?token=abc12345&next=billing"
    )
    feats = engine.extract_features(url)

    assert set(feats.keys()) == set(engine.FEATURE_NAMES)
    assert feats["url_length"] == len(url)
    assert feats["host_length"] > 0
    assert feats["path_length"] == len("/auth/account/confirm")
    assert feats["query_length"] == len("token=abc12345&next=billing")
    assert feats["subdomain_depth"] == 4  # login, paypal, com, xn--verify-8a
    assert feats["ip_address_flag"] == 0
    assert feats["at_symbol_count"] == 1
    assert feats["punycode_flag"] == 1
    assert feats["hyphen_count"] >= 2
    assert feats["digit_count"] >= 10
    assert feats["digit_letter_ratio"] > 0.0
    assert feats["suspicious_word_count"] >= 5
    assert feats["char_entropy"] > 3.5
    assert feats["host_entropy"] > 3.0
    assert feats["is_url_shortener"] == 0
    assert feats["tld_length"] == 3
    assert feats["tld_in_subdomain"] == 1
    assert feats["suspicious_tld_flag"] == 1
    assert feats["num_params"] == 2
    assert feats["non_standard_port_flag"] == 1


def test_feature_extraction_ip_shortener_and_unicode_idn(monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    engine = LexicalURLEngine(model_path=Path("__no_model_needed__"))

    # IPv4 literal
    f_ipv4 = engine.extract_features("http://198.51.100.42/login")
    assert f_ipv4["ip_address_flag"] == 1
    assert f_ipv4["subdomain_depth"] == 0
    assert extract_registered_domain("http://198.51.100.42/login") == "198.51.100.42"

    # IPv6 literal
    f_ipv6 = engine.extract_features("http://[2001:db8::1]/signin")
    assert f_ipv6["ip_address_flag"] == 1
    assert f_ipv6["subdomain_depth"] == 0

    # Obfuscated decimal IPv4 literal
    f_dec_ip = engine.extract_features("http://2130706433/verify")
    assert f_dec_ip["ip_address_flag"] == 1

    # URL shortener
    f_short = engine.extract_features("https://bit.ly/3xyzABC")
    assert f_short["is_url_shortener"] == 1
    assert extract_registered_domain("https://bit.ly/3xyzABC") == "bit.ly"

    # Non-shortener
    f_normal = engine.extract_features("https://docs.python.org/3/library/urllib.parse.html")
    assert f_normal["is_url_shortener"] == 0
    assert f_normal["subdomain_depth"] == 1
    assert f_normal["punycode_flag"] == 0
    assert f_normal["suspicious_tld_flag"] == 0

    # Raw Unicode IDN triggers punycode_flag offline
    f_idn = engine.extract_features("https://p\u0430ypal.com/login")
    assert f_idn["punycode_flag"] == 1


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "not-a-url",
        "ftp://files.example.com/file.zip",
        "javascript:alert(1)",
        "mailto:user@example.com",
        "http://",
        "https:///just-a-path",
        "http://example.com:99999/badport",
        "http://example.com:notaport/x",
        "http://has space.com/path",
        "http://singlelabel/login",
        "http://bad..domain.com/path",
    ],
)
def test_unparseable_urls_rejected_strictly(bad_url: str, monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    assert parse_url_strict(bad_url) is None
    engine = LexicalURLEngine(model_path=Path("__no_model_needed__"))
    with pytest.raises(ValueError):
        engine.extract_features(bad_url)


def test_saved_model_loads_and_scores_without_network(monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    assert DEFAULT_MODEL_PATH.exists(), f"Expected saved model at {DEFAULT_MODEL_PATH}"

    engine = LexicalURLEngine()
    assert engine.is_loaded

    benign_url = "https://docs.python.org/3/library/urllib.parse.html"
    phish_url = (
        "http://secure-login.paypal.com.verify-account-update99.top"
        "/webscr/signin/confirm?id=8839102&verify=true"
    )

    p_benign = engine.predict_proba(benign_url)
    p_phish = engine.predict_proba(phish_url)

    assert p_benign is not None and 0.0 <= p_benign <= 1.0
    assert p_phish is not None and 0.0 <= p_phish <= 1.0
    assert p_phish > p_benign


def test_no_urls_or_unparseable_reports_no_evidence_never_safe(monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    engine = LexicalURLEngine()

    # Empty URL list -> no evidence
    empty_res = engine.score_urls([])
    assert empty_res.p_url is None
    assert empty_res.m_url == 0
    assert empty_res.url_scores == {}
    assert empty_res.top_url is None

    # Only unparseable strings -> no evidence, never 0.0 / safe
    bad_res = engine.score_urls(["not a url", "javascript:void(0)", "http://bad:99999"])
    assert bad_res.p_url is None
    assert bad_res.m_url == 0
    assert bad_res.url_scores == {}
    assert len(bad_res.unparseable_urls) == 3

    # Shared schema & meta-fusion integration: m_url=0 must NOT dilute p_email
    mod_only_url = bad_res.to_modality_scores()
    assert mod_only_url == ModalityScores(p_url=None, modality_mask=[0, 0, 0])
    assert mod_only_url.m_url == 0

    mod_bec = bad_res.to_modality_scores(p_email=0.88)
    assert mod_bec.modality_mask == [1, 0, 0]
    assert compute_probabilistic_or(mod_bec) == 0.88
    verdict = fuse_modalities(mod_bec, tier=1)
    assert verdict.status == VerdictStatus.BLOCK
    assert verdict.p_fused == 0.88


def test_multi_url_email_uses_max_and_preserves_per_url_scores(monkeypatch: pytest.MonkeyPatch):
    _block_all_network(monkeypatch)
    engine = LexicalURLEngine()

    urls = [
        "https://docs.python.org/3/tutorial/index.html",
        "http://198.51.100.12/login/verify-password-update?account=1",
        "not-a-valid-url",
        "https://en.wikipedia.org/wiki/Phishing",
    ]
    email = ParsedEmail(
        message_id="<msg-1@example.com>",
        subject="Check these links",
        body_plain="Links included",
        extracted_urls=urls,
    )
    res = engine.score_email(email)

    assert res.m_url == 1
    assert res.p_url is not None
    assert len(res.url_scores) == 3
    assert res.unparseable_urls == ["not-a-valid-url"]
    assert res.p_url == max(res.url_scores.values())
    assert res.top_url in res.url_scores
    assert res.url_scores[res.top_url] == res.p_url

    mod = res.to_modality_scores(p_email=0.40)
    assert mod.modality_mask == [1, 1, 0]
    assert mod.p_url == res.p_url


def test_export_url_scores_and_merge_with_fusion_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _block_all_network(monkeypatch)
    engine = LexicalURLEngine()

    emails_df = pd.DataFrame(
        [
            {
                "sample_id": "EMAIL-001",
                "campaign_id": "CAMP-A",
                "label": 1,
                "urls": json.dumps(
                    [
                        "https://example.org/help",
                        "http://login-verify.paypal.com.evil-auth.top/signin?id=1",
                    ]
                ),
            },
            {
                "sample_id": "EMAIL-002",
                "campaign_id": "CAMP-B",
                "label": 0,
                "body_plain": "Read docs at https://docs.python.org/3/library/json.html",
            },
            {
                "sample_id": "EMAIL-003",
                "campaign_id": "CAMP-C",
                "label": 1,
                "urls": "",  # zero-link BEC -> no evidence
            },
            {
                "sample_id": "EMAIL-004",
                "campaign_id": "CAMP-C",
                "label": 0,
                "urls": "not-a-url|javascript:alert(1)",  # unparseable -> no evidence
            },
        ]
    )

    exported = score_emails_dataframe(emails_df, engine)
    assert list(exported["sample_id"]) == ["EMAIL-001", "EMAIL-002", "EMAIL-003", "EMAIL-004"]
    assert list(exported["m_url"]) == [1, 1, 0, 0]
    assert np.isfinite(exported.loc[0, "p_url"])
    assert np.isfinite(exported.loc[1, "p_url"])
    assert pd.isna(exported.loc[2, "p_url"])
    assert pd.isna(exported.loc[3, "p_url"])

    # Per-URL scores preserved in url_scores_json
    per_url_0 = json.loads(exported.loc[0, "url_scores_json"])
    assert len(per_url_0) == 2
    assert np.isclose(exported.loc[0, "p_url"], max(per_url_0.values()), atol=1e-6)

    # Merge strictly by sample_id into a fusion_harness-format table and validate
    fusion_df = generate_simulated_dataset(n_campaigns=2, samples_per_campaign=2, seed=1)
    fusion_df["sample_id"] = ["EMAIL-001", "EMAIL-002", "EMAIL-003", "EMAIL-004"]
    merged = merge_url_scores_into_fusion_df(fusion_df, exported)
    validate_dataset(merged)
    assert list(merged["m_url"]) == [1, 1, 0, 0]
    assert pd.isna(merged.loc[2, "p_url"])

    # Missing sample_id must raise rather than silently joining
    with pytest.raises(ValueError, match="missing"):
        merge_url_scores_into_fusion_df(fusion_df, exported.iloc[:2])

    # CLI round-trip
    in_csv = tmp_path / "emails.csv"
    out_csv = tmp_path / "url_scores.csv"
    emails_df.to_csv(in_csv, index=False)
    rc = export_main(["--input", str(in_csv), "--output", str(out_csv)])
    assert rc == 0
    reloaded = pd.read_csv(out_csv)
    assert len(reloaded) == 4
    assert list(reloaded["m_url"]) == [1, 1, 0, 0]
