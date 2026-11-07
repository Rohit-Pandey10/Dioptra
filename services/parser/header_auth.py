"""RFC 5322 header authentication parser (SPF, DKIM, DMARC signals)."""

from typing import Any

from core.schemas import AuthResult


def extract_authentication_results(headers: dict[str, str] | list[tuple[str, str]]) -> AuthResult:
    """Parse Authentication-Results and Received-SPF headers to extract verification statuses.

    Args:
        headers: Dictionary or list of tuples containing email headers.

    Returns:
        AuthResult containing parsed SPF, DKIM, and DMARC statuses.
    """
    raise NotImplementedError("Authentication header parsing is not yet implemented.")


def verify_spf(sender_ip: str, sender_domain: str, helo_name: str | None = None) -> str:
    """Perform direct SPF check against sender DNS records using pyspf.

    Args:
        sender_ip: IP address of the SMTP client.
        sender_domain: Domain claimed in the MAIL FROM envelope.
        helo_name: Hostname provided in SMTP HELO/EHLO command.

    Returns:
        SPF result string ('pass', 'fail', 'softfail', 'neutral', 'none').
    """
    raise NotImplementedError("SPF verification is not yet implemented.")


def verify_dkim(raw_message: bytes) -> str:
    """Verify cryptographic DKIM signature on the raw email message using dkimpy.

    Args:
        raw_message: Unmodified raw RFC 5322 email bytes.

    Returns:
        DKIM status string ('pass', 'fail', 'none').
    """
    raise NotImplementedError("DKIM verification is not yet implemented.")


def verify_dmarc(
    sender_domain: str, spf_result: str, dkim_result: str, dkim_domain: str | None = None
) -> dict[str, Any]:
    """Evaluate DMARC alignment and policy based on RFC 7489.

    Args:
        sender_domain: Domain from the RFC 5322 From header.
        spf_result: Evaluated SPF result.
        dkim_result: Evaluated DKIM result.
        dkim_domain: Domain from the valid DKIM signature (d= tag).

    Returns:
        Dictionary with DMARC status and alignment details.
    """
    raise NotImplementedError("DMARC verification is not yet implemented.")
