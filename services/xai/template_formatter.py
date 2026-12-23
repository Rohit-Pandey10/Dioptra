"""Deterministic template formatters for end-user banners and SOC triage cards.

Runs with zero inline LLM latency by assembling plain-language banners and
structured Markdown triage cards from calibrated scores, TreeSHAP attributions,
self-attention tokens, and decoupled forensic context.
"""

from __future__ import annotations

from core.schemas import Verdict, VerdictStatus


def _top_positive_shap(shap_values: dict[str, float], limit: int = 3) -> list[tuple[str, float]]:
    positives = [(name, float(val)) for name, val in shap_values.items() if float(val) > 0]
    positives.sort(key=lambda kv: kv[1], reverse=True)
    return positives[:limit]


def _top_abs_shap(shap_values: dict[str, float], limit: int = 6) -> list[tuple[str, float]]:
    ranked = sorted(
        ((name, float(val)) for name, val in shap_values.items() if float(val) != 0.0),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    return ranked[:limit]


def _format_prob(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A (absent)"


def format_user_warning_banner(verdict: Verdict) -> str:
    """Format a plain-language in-mail warning banner for end users.

    Never exposes internal model scores, raw SHAP floats, or HTML from untrusted input.
    Explicitly frames ``NO_EVIDENCE`` as unassessed rather than safe.

    Args:
        verdict: Final Verdict object.

    Returns:
        Plain-text warning banner suitable for email header injection or UI display.
    """
    status = verdict.status
    if status == VerdictStatus.NO_EVIDENCE:
        return (
            "[UNASSESSED] Dioptra could not evaluate this message because no text, URL, "
            "or webpage content was available. Do not treat it as verified safe."
        )

    if status == VerdictStatus.PASS:
        return (
            "No phishing indicators triggered. As always, confirm unexpected payment "
            "or password requests directly with the sender."
        )

    header_map = {
        VerdictStatus.BLOCK: "WARNING — High risk of phishing",
        VerdictStatus.FLAG: "CAUTION — Suspicious message detected",
        VerdictStatus.AMBIGUOUS: "CAUTION — Message requires further review",
    }
    headline = header_map.get(status, "CAUTION — Review this message carefully")

    factors: list[str] = []
    if verdict.xai_explanation and verdict.xai_explanation.top_risk_factors:
        # Strip technical "(feature: +0.123)" suffix for end-user readability
        for item in verdict.xai_explanation.top_risk_factors[:3]:
            clean = item.split(" (", 1)[0].strip()
            if clean and clean not in factors:
                factors.append(clean)

    if not factors:
        for reason in verdict.reasons:
            lower = reason.lower()
            if "threshold" in lower or "ambiguous band" in lower or "benign" in lower:
                continue
            clean = reason.split(" (p_", 1)[0].strip()
            if clean and clean not in factors:
                factors.append(clean)
            if len(factors) >= 3:
                break

    action = (
        "Do not click links, enter passwords, or reply with sensitive information."
        if status == VerdictStatus.BLOCK
        else "Verify the sender and any links through a separate trusted channel before acting."
    )
    if verdict.queued_for_tier2:
        action += " Links in this message have been queued for deeper webpage inspection."

    if factors:
        return f"[{headline}] Key signals: {'; '.join(factors)}. {action}"
    return f"[{headline}] {action}"


def format_soc_narrative(verdict: Verdict) -> str:
    """Format a structured Markdown incident triage card for SOC analysts and SIEM exports.

    Includes:
    - Fused posterior score, tier, routing status, and sub-model probabilities/mask
    - Engine telemetry (``engine_status`` / live vs. stub mode)
    - Top TreeSHAP feature attributions
    - Top DistilBERT self-attention tokens (when extracted)
    - Tier-2 DOM / routing reasons
    - Decoupled forensic attribution (originating IP, GeoIP, campaign cluster)

    Args:
        verdict: Final Verdict object.

    Returns:
        Structured Markdown triage card.
    """
    scores = verdict.modality_scores
    mask = scores.modality_mask if scores else [0, 0, 0]
    p_fused_str = _format_prob(verdict.p_fused)

    lines: list[str] = [
        f"## Dioptra Incident Triage — `{verdict.status.value.upper()}` (Tier {verdict.tier})",
        "",
        f"- **Fused Risk Score (`p_fused`):** `{p_fused_str}`",
        f"- **Queued for Tier-2 Sandbox:** `{verdict.queued_for_tier2}`",
        f"- **Modality Mask `[email, url, dom]`:** `{mask}`",
    ]

    if verdict.scan_id:
        lines.append(f"- **Scan ID:** `{verdict.scan_id}`")

    if verdict.engine_status:
        modes = ", ".join(f"{k}={v}" for k, v in verdict.engine_status.items())
        lines.append(f"- **Engine Status:** `{modes}`")

    lines.extend(
        [
            "",
            "### Sub-Model Probabilities",
            "| Modality | Mask | Probability |",
            "| :--- | :---: | :---: |",
            f"| Email Text (`p_email`) | `{mask[0]}` | `{_format_prob(scores.p_email if scores else None)}` |",
            f"| Lexical URL (`p_url`) | `{mask[1]}` | `{_format_prob(scores.p_url if scores else None)}` |",
            f"| Webpage DOM (`p_dom`) | `{mask[2]}` | `{_format_prob(scores.p_dom if scores else None)}` |",
        ]
    )

    if verdict.reasons:
        lines.extend(["", "### Decision & Inspection Reasons"])
        for reason in verdict.reasons:
            lines.append(f"- {reason}")

    xai = verdict.xai_explanation
    if xai is not None:
        if xai.tabular_shap_values:
            top_pos = _top_positive_shap(xai.tabular_shap_values, limit=3)
            top_abs = _top_abs_shap(xai.tabular_shap_values, limit=6)
            lines.extend(["", "### Top TreeSHAP Attributions (Log-Odds)"])
            for name, val in top_abs:
                direction = "risk ↑" if val > 0 else "risk ↓"
                lines.append(f"- `{name}`: `{val:+.4f}` ({direction})")
            if top_pos:
                top_pos_str = ", ".join(f"`{k}` ({v:+.3f})" for k, v in top_pos)
                lines.append(f"- **Primary positive drivers:** {top_pos_str}")

        if xai.token_attentions:
            tokens_fmt = ", ".join(
                f"`{item.get('token', '?')}` ({float(item.get('attention', 0.0)):.3f})"
                for item in xai.token_attentions[:8]
            )
            lines.extend(["", "### Top Text Attention Tokens", f"- {tokens_fmt}"])

    forensics = verdict.forensic_report
    if forensics is not None:
        lines.extend(["", "### Forensic Attribution (Decoupled from ML Score)"])
        lines.append(f"- **Originating IP:** `{forensics.originating_ip or 'unknown'}`")
        if forensics.geoip:
            lines.append(f"- **GeoIP / ASN:** `{forensics.geoip}`")
        if forensics.campaign_cluster_id:
            lines.append(f"- **Campaign Cluster ID:** `{forensics.campaign_cluster_id}`")
        if forensics.related_campaign_urls:
            urls_str = ", ".join(f"`{u}`" for u in forensics.related_campaign_urls[:5])
            lines.append(f"- **Related Campaign URLs:** {urls_str}")
        if forensics.notes:
            for note in forensics.notes:
                lines.append(f"- Note: {note}")

    return "\n".join(lines)
