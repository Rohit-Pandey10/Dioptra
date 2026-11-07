"""Unit tests for configuration defaults and environment overrides."""

from core.config import Settings, settings


def test_default_thresholds():
    assert settings.P_PASS == 0.35
    assert settings.P_BLOCK == 0.85
    assert settings.P_PASS < settings.P_BLOCK


def test_default_timeouts_and_sla():
    assert settings.TIER1_TIMEOUT_MS == 50
    assert settings.URL_MODEL_TIMEOUT_MS == 5
    assert settings.TEXT_MODEL_TIMEOUT_MS == 45
    assert settings.TIER2_NAVIGATION_TIMEOUT_SEC == 5.0


def test_worker_caps():
    assert settings.CELERY_WORKER_CONCURRENCY == 8
    assert settings.PLAYWRIGHT_MAX_CONCURRENT_TABS == 8


def test_env_override(monkeypatch):
    monkeypatch.setenv("P_PASS", "0.40")
    monkeypatch.setenv("P_BLOCK", "0.90")
    custom_settings = Settings()
    assert custom_settings.P_PASS == 0.40
    assert custom_settings.P_BLOCK == 0.90
