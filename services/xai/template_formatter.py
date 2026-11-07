"""Template formatting for user-facing warning banners and SOC analyst triage console."""

from core.schemas import Verdict


def format_user_warning_banner(verdict: Verdict) -> str:
    """Format an in-mail warning banner for email clients (M365 / Google Workspace).

    Highlights actionable, plain-language risk factors (sender misalignment,
    artificial urgency, lookalike domain) without exposing internal technical details.

    Args:
        verdict: Final Verdict object.

    Returns:
        HTML or formatted text string for email header injection.
    """
    raise NotImplementedError("format_user_warning_banner is not yet implemented.")


def format_soc_narrative(verdict: Verdict) -> str:
    """Format an incident triage card for SOC analysts and SIEM exports.

    Includes:
    - Fused posterior score and sub-model probabilities
    - Top TreeSHAP feature attributions
    - Text attention tokens
    - Tier-2 DOM findings (external actions, password inputs)
    - Decoupled forensic attribution (originating IP, GeoIP, campaign cluster)

    Args:
        verdict: Final Verdict object.

    Returns:
        Structured Markdown string suitable for SOC consoles or Jira/SIEM tickets.
    """
    raise NotImplementedError("format_soc_narrative is not yet implemented.")
