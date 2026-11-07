"""RFC 5322 header authentication parser (SPF, DKIM, DMARC signals)."""

import re
from typing import Any

from core.schemas import AuthResult

# Regex patterns for Authentication-Results header tokens
_SPF_STATUS_RE = re.compile(r"\bspf\s*=\s*([a-zA-Z]+)", re.I)
_DKIM_STATUS_RE = re.compile(r"\bdkim\s*=\s*([a-zA-Z]+)", re.I)
_DMARC_STATUS_RE = re.compile(r"\bdmarc\s*=\s*([a-zA-Z]+)", re.I)
_SPF_DOMAIN_RE = re.compile(
    r"\bsmtp\.(?:mailfrom|helo)\s*=\s*([a-zA-Z0-9][-a-zA-Z0-9]*(?:\.[a-zA-Z0-9][-a-zA-Z0-9]*)+)",
    re.I,
)
_DKIM_DOMAIN_RE = re.compile(
    r"\bheader\.(?:i|d)\s*=\s*([a-zA-Z0-9][-a-zA-Z0-9]*(?:\.[a-zA-Z0-9][-a-zA-Z0-9]*)+)", re.I
)


def extract_authentication_results(headers: dict[str, str] | list[tuple[str, str]]) -> AuthResult:
    """Parse Authentication-Results and Received-SPF headers to extract verification statuses.

    Args:
        headers: Dictionary or list of tuples containing email headers.

    Returns:
        AuthResult containing parsed SPF, DKIM, and DMARC statuses.
    """
    if isinstance(headers, list):
        headers_dict = {k.lower(): v for k, v in headers}
    else:
        headers_dict = {k.lower(): v for k, v in headers.items()}

    spf_status = "none"
    dkim_status = "none"
    dmarc_status = "none"
    spf_domain = None
    dkim_domain = None
    dmarc_aligned = False

    # Check Authentication-Results header
    auth_results_header = headers_dict.get("authentication-results", "")
    if auth_results_header:
        spf_m = _SPF_STATUS_RE.search(auth_results_header)
        if spf_m:
            spf_status = spf_m.group(1).lower()

        dkim_m = _DKIM_STATUS_RE.search(auth_results_header)
        if dkim_m:
            dkim_status = dkim_m.group(1).lower()

        dmarc_m = _DMARC_STATUS_RE.search(auth_results_header)
        if dmarc_m:
            dmarc_status = dmarc_m.group(1).lower()

        spf_dom_m = _SPF_DOMAIN_RE.search(auth_results_header)
        if spf_dom_m:
            spf_domain = spf_dom_m.group(1).lower()

        dkim_dom_m = _DKIM_DOMAIN_RE.search(auth_results_header)
        if dkim_dom_m:
            dkim_domain = dkim_dom_m.group(1).lower()

    # Check Received-SPF header if not found above
    if spf_status == "none":
        recv_spf = headers_dict.get("received-spf", "")
        if recv_spf:
            parts = recv_spf.strip().split()
            if parts:
                spf_status = parts[0].lower()

    # DMARC alignment heuristic: if SPF or DKIM passed with matching domain
    from_header = headers_dict.get("from", "")
    from_domain = ""
    if "@" in from_header:
        from_domain = from_header.split("@")[-1].strip(" >").lower()

    if from_domain:
        if (
            spf_status == "pass"
            and spf_domain
            and (from_domain == spf_domain or from_domain.endswith(f".{spf_domain}"))
        ):
            dmarc_aligned = True
        elif (
            dkim_status == "pass"
            and dkim_domain
            and (from_domain == dkim_domain or from_domain.endswith(f".{dkim_domain}"))
        ):
            dmarc_aligned = True

    return AuthResult(
        spf=spf_status,
        dkim=dkim_status,
        dmarc=dmarc_status,
        spf_domain=spf_domain,
        dkim_domain=dkim_domain,
        dmarc_aligned=dmarc_aligned,
    )


def verify_spf(sender_ip: str, sender_domain: str, helo_name: str | None = None) -> str:
    """Perform direct SPF check against sender DNS records using pyspf."""
    try:
        import spf

        res, _, _ = spf.check2(i=sender_ip, s=sender_domain, h=helo_name or sender_domain)
        return str(res).lower()
    except Exception:
        return "none"


def verify_dkim(raw_message: bytes) -> str:
    """Verify cryptographic DKIM signature on the raw email message using dkimpy."""
    try:
        import dkim

        valid = dkim.verify(raw_message)
        return "pass" if valid else "fail"
    except Exception:
        return "none"


def verify_dmarc(
    sender_domain: str, spf_result: str, dkim_result: str, dkim_domain: str | None = None
) -> dict[str, Any]:
    """Evaluate DMARC alignment and policy based on RFC 7489."""
    aligned = False
    if spf_result == "pass":
        aligned = True
    elif dkim_result == "pass" and dkim_domain and sender_domain.endswith(dkim_domain):
        aligned = True

    status = "pass" if aligned else "fail"
    return {"status": status, "aligned": aligned, "domain": sender_domain}
