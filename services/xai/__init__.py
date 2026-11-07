"""Explainable AI (XAI) modules for Dioptra."""

from services.xai.template_formatter import format_soc_narrative, format_user_warning_banner
from services.xai.treeshap_engine import TreeSHAPEngine

__all__ = ["TreeSHAPEngine", "format_soc_narrative", "format_user_warning_banner"]
