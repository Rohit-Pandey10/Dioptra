"""Configuration management for Dioptra loaded from environment variables."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General environment
    APP_ENV: str = Field(
        default="development", description="Environment: development, test, production"
    )
    LOG_LEVEL: str = Field(default="INFO", description="Application log level")

    # Gateway service bindings
    GATEWAY_HOST: str = Field(default="0.0.0.0", description="Gateway host binding")
    GATEWAY_PORT: int = Field(default=8000, description="Gateway port binding")
    GATEWAY_CALLBACK_BASE_URL: str | None = Field(
        default=None,
        description="Externally routable gateway base URL for Tier-2 callbacks (e.g. http://gateway:8000)",
    )

    # Redis and Celery queue config
    REDIS_URL: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    CELERY_BROKER_URL: str = Field(
        default="redis://localhost:6379/0", description="Celery broker URL"
    )
    CELERY_RESULT_BACKEND: str = Field(
        default="redis://localhost:6379/0", description="Celery result backend URL"
    )
    CELERY_WORKER_CONCURRENCY: int = Field(default=8, description="Celery worker concurrency")

    # Decision thresholds for tri-state routing
    # P_final < P_PASS (0.35) -> Low risk, pass inline
    # P_final > P_BLOCK (0.85) -> High risk, block/quarantine inline
    # P_PASS <= P_final <= P_BLOCK -> Ambiguous risk, allow/queue for Tier-2 DOM sandbox
    P_PASS: float = Field(default=0.35, description="Pass threshold for benign classification")
    P_BLOCK: float = Field(default=0.85, description="Block threshold for phishing classification")

    # SLA and Timeout budgets
    TIER1_TIMEOUT_MS: int = Field(
        default=50, description="Target SLA budget for Tier-1 synchronous inference in ms"
    )
    URL_MODEL_TIMEOUT_MS: int = Field(
        default=5, description="Target SLA budget for lexical URL inference in ms"
    )
    TEXT_MODEL_TIMEOUT_MS: int = Field(
        default=45, description="Target SLA budget for text NLP inference in ms"
    )
    TIER2_NAVIGATION_TIMEOUT_SEC: float = Field(
        default=5.0, description="Hard timeout for Playwright tab navigation in seconds"
    )

    # Playwright worker constraints
    PLAYWRIGHT_MAX_CONCURRENT_TABS: int = Field(
        default=8, description="Maximum concurrent browser tabs"
    )
    PLAYWRIGHT_HEADLESS: bool = Field(default=True, description="Run Playwright in headless mode")
    PLAYWRIGHT_STEALTH: bool = Field(
        default=True, description="Enable playwright-stealth evasive countermeasures"
    )

    # Decoupled Forensics
    MAXMIND_DB_PATH: str = Field(
        default="/opt/geoip/GeoLite2-City.mmdb", description="Path to MaxMind GeoIP MMDB file"
    )
    CAMPAIGN_GRAPH_PERSISTENCE_PATH: str = Field(
        default="data/campaign_graph.gml", description="Path to save NetworkX graph"
    )

    # ML Model weights
    MODEL_REGISTRY_PATH: str = Field(
        default="services/models/weights", description="Directory storing model weights"
    )


settings = Settings()
