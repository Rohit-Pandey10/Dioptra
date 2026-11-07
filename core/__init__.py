"""Core configuration and shared Pydantic data schemas for Dioptra."""

from core.config import settings
from core.schemas import (
    AuthResult,
    EmailPayload,
    ForensicReport,
    ModalityScores,
    ParsedEmail,
    SandboxResult,
    Verdict,
    VerdictStatus,
    XAIExplanation,
)

__all__ = [
    "settings",
    "AuthResult",
    "EmailPayload",
    "ForensicReport",
    "ModalityScores",
    "ParsedEmail",
    "SandboxResult",
    "Verdict",
    "VerdictStatus",
    "XAIExplanation",
]
