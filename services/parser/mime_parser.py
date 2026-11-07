"""MIME and RFC 5322 email parsing module."""

from core.schemas import ParsedEmail


def extract_urls(body_text: str, body_html: str | None = None) -> list[str]:
    """Extract deduplicated URLs from plain text and HTML bodies.

    Args:
        body_text: Plain text representation of email body.
        body_html: Raw HTML representation of email body, if present.

    Returns:
        List of distinct absolute URLs.
    """
    raise NotImplementedError("URL extraction from email body is not yet implemented.")


def parse_mime_email(raw_content: bytes | str) -> ParsedEmail:
    """Parse raw RFC 5322 MIME message into structured ParsedEmail schema.

    Extracts:
    - Headers (From, To, Subject, Message-ID, Received, Authentication-Results)
    - Body components (text/plain, text/html)
    - Links embedded in plain text or anchor tags
    - Ordered Received hops for downstream forensics

    Args:
        raw_content: Raw email content as bytes or RFC 5322 formatted string.

    Returns:
        ParsedEmail instance.
    """
    raise NotImplementedError("MIME email parser is not yet implemented.")
