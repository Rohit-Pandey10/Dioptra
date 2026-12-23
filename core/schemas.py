"""Shared Pydantic v2 schemas and data contracts for Dioptra."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VerdictStatus(str, Enum):
    PASS = "pass"
    BLOCK = "block"
    FLAG = "flag"
    AMBIGUOUS = "ambiguous"
    NO_EVIDENCE = "no_evidence"


class AuthResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    spf: str = Field(
        default="none", description="SPF validation status (pass, fail, softfail, neutral, none)"
    )
    dkim: str = Field(default="none", description="DKIM validation status (pass, fail, none)")
    dmarc: str = Field(default="none", description="DMARC validation status (pass, fail, none)")
    spf_domain: str | None = Field(default=None, description="Domain checked for SPF")
    dkim_domain: str | None = Field(default=None, description="Domain signing DKIM")
    dmarc_aligned: bool = Field(
        default=False, description="Whether sender domain aligns with SPF/DKIM"
    )


class EmailPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    raw_eml: str | None = Field(default=None, description="Raw RFC 5322 MIME string or base64")
    message_id: str | None = Field(default=None, description="Message-ID header")
    sender: str | None = Field(default=None, description="Envelope sender or From address")
    recipient: str | None = Field(default=None, description="Envelope recipient or To address")
    subject: str | None = Field(default=None, description="Email subject line")
    body_plain: str | None = Field(default=None, description="Plain text body content")
    body_html: str | None = Field(default=None, description="HTML body content")
    headers: dict[str, str] = Field(
        default_factory=dict, description="Parsed header key-value pairs"
    )


class ParsedEmail(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: str | None = Field(default=None, description="Extracted Message-ID")
    sender: str = Field(default="", description="From address")
    recipient: str = Field(default="", description="To address")
    subject: str = Field(default="", description="Extracted subject line")
    body_plain: str = Field(default="", description="Extracted plain text body")
    body_html: str | None = Field(default=None, description="Extracted raw HTML body")
    extracted_urls: list[str] = Field(
        default_factory=list, description="All deduplicated URLs extracted from body and links"
    )
    received_headers: list[str] = Field(
        default_factory=list, description="Ordered Received headers for hop analysis"
    )
    auth: AuthResult = Field(
        default_factory=AuthResult, description="Authentication indicators (SPF, DKIM, DMARC)"
    )
    headers: dict[str, str] = Field(default_factory=dict, description="All extracted header fields")


class ModalityScores(BaseModel):
    """Calibrated posterior probabilities for each modality with presence mask M=[m_email, m_url, m_dom]."""

    model_config = ConfigDict(extra="ignore")

    p_email: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated risk probability from text/intent model",
    )
    p_url: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated risk probability from lexical URL model",
    )
    p_dom: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Calibrated risk probability from Tier-2 DOM structural model",
    )
    modality_mask: list[int] = Field(
        default_factory=lambda: [0, 0, 0],
        description="Binary presence vector M=[m_email, m_url, m_dom] where 1=present, 0=absent",
    )

    @model_validator(mode="after")
    def validate_mask_and_scores(self) -> "ModalityScores":
        if "modality_mask" not in self.model_fields_set:
            self.modality_mask = [
                1 if self.p_email is not None else 0,
                1 if self.p_url is not None else 0,
                1 if self.p_dom is not None else 0,
            ]
            return self

        if len(self.modality_mask) != 3 or any(m not in (0, 1) for m in self.modality_mask):
            raise ValueError(
                "modality_mask must be a 3-element binary list [m_email, m_url, m_dom]"
            )

        for name, prob, flag in (
            ("p_email", self.p_email, self.modality_mask[0]),
            ("p_url", self.p_url, self.modality_mask[1]),
            ("p_dom", self.p_dom, self.modality_mask[2]),
        ):
            if flag == 1 and prob is None:
                raise ValueError(f"{name} cannot be None when its modality_mask flag is 1")
            if flag == 0 and prob is not None:
                raise ValueError(f"{name} is provided ({prob}) but its modality_mask flag is 0")
        return self

    @property
    def m_email(self) -> int:
        return self.modality_mask[0] if len(self.modality_mask) > 0 else 0

    @property
    def m_url(self) -> int:
        return self.modality_mask[1] if len(self.modality_mask) > 1 else 0

    @property
    def m_dom(self) -> int:
        return self.modality_mask[2] if len(self.modality_mask) > 2 else 0


class XAIExplanation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    summary: str = Field(description="High-level explanation summary")
    token_attentions: list[dict[str, Any]] = Field(
        default_factory=list, description="Self-attention highlights for email tokens"
    )
    tabular_shap_values: dict[str, float] = Field(
        default_factory=dict, description="TreeSHAP feature contributions for tabular features"
    )
    top_risk_factors: list[str] = Field(
        default_factory=list, description="Human-readable top risk drivers"
    )
    banner_message: str | None = Field(
        default=None, description="Plain-language banner for end-user in-mail display"
    )
    soc_narrative: str | None = Field(
        default=None, description="Detailed narrative for SOC triage console"
    )


class SandboxResult(BaseModel):
    """Result of Tier-2 Playwright DOM inspection. Unreachable URLs must return m_dom=0, never raise."""

    model_config = ConfigDict(extra="ignore")

    url: str = Field(description="Target URL submitted to the sandbox")
    scan_id: str | None = Field(
        default=None,
        description="Optional Tier-1 scan correlation ID used to re-fuse callback results",
    )
    final_url: str | None = Field(
        default=None, description="Destination URL after HTTP/JS redirects"
    )
    status_code: int | None = Field(default=None, description="HTTP response status code")
    reachable: bool = Field(
        default=False, description="Whether the webpage was reachable within timeout"
    )
    has_password_input: bool = Field(
        default=False, description="Presence of <input type='password'>"
    )
    external_form_actions: list[str] = Field(
        default_factory=list, description="List of form actions pointing to external domains"
    )
    anchor_domain_mismatches: list[dict[str, str]] = Field(
        default_factory=list,
        description="Anchor tags where visible text domain does not match href target domain",
    )
    dom_features: dict[str, Any] = Field(
        default_factory=dict, description="Extracted structural DOM feature dictionary"
    )
    p_dom: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Risk probability scored by LightGBM"
    )
    m_dom: int = Field(
        default=0,
        ge=0,
        le=1,
        description="Modality presence indicator: 1 if reachable and parsed, 0 otherwise",
    )
    error_message: str | None = Field(
        default=None, description="Captured error string if unreachable or timeout occurred"
    )
    execution_time_ms: float | None = Field(
        default=None, description="Inspection latency in milliseconds"
    )


class ForensicReport(BaseModel):
    """Attribution and forensics context, strictly decoupled from the ML classification score."""

    model_config = ConfigDict(extra="ignore")

    originating_ip: str | None = Field(
        default=None, description="Originating public IP from Received hop analysis"
    )
    hops: list[dict[str, Any]] = Field(
        default_factory=list, description="Parsed Received header hop trail"
    )
    geoip: dict[str, Any] | None = Field(
        default=None, description="MaxMind GeoIP & ASN lookup results"
    )
    campaign_cluster_id: str | None = Field(
        default=None, description="NetworkX campaign cluster identifier"
    )
    related_campaign_urls: list[str] = Field(
        default_factory=list, description="Co-occurring URLs within the detected cluster"
    )
    notes: list[str] = Field(
        default_factory=list, description="Forensic analyst notes and heuristics"
    )


class Verdict(BaseModel):
    """Final decision verdict after Tier 1 or Tier 2 fusion."""

    model_config = ConfigDict(extra="ignore")

    status: VerdictStatus = Field(
        description="Decision status: pass, flag, block, ambiguous, no_evidence"
    )
    p_fused: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Final fused phishing probability (None when status is no_evidence)",
    )
    reasons: list[str] = Field(
        default_factory=list, description="Human-readable decision rationale"
    )
    tier: int = Field(
        default=1,
        description="Tier that produced this verdict: 1 (synchronous inline) or 2 (asynchronous sandbox)",
    )
    queued_for_tier2: bool = Field(
        default=False, description="True if score was ambiguous and job was placed in Celery queue"
    )
    modality_scores: ModalityScores | None = Field(
        default=None, description="Modality score breakdown and mask"
    )
    xai_explanation: XAIExplanation | None = Field(
        default=None, description="Explainable AI signals"
    )
    forensic_report: ForensicReport | None = Field(
        default=None, description="Decoupled forensic attribution details"
    )
    scan_id: str | None = Field(
        default=None,
        description="Correlation ID for async Tier-2 polling via GET /api/v1/scan/{scan_id}",
    )
    engine_status: dict[str, str] = Field(
        default_factory=dict,
        description="Active runtime mode per engine (e.g. text=onnx_int8|stub, url=lgbm|stub, dom=lgbm|fallback, fusion=...)",
    )
