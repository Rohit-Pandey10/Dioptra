"""MIME and RFC 5322 email parsing module."""

import email
import email.policy
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from core.schemas import ParsedEmail
from services.parser.header_auth import extract_authentication_results

# Regex to match URLs in plain text
_URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\)\],]+",
    re.IGNORECASE,
)


def html_to_text(html: str) -> str:
    """Extract visible plain text from an HTML fragment."""
    return BeautifulSoup(html, "html.parser").get_text(separator=" ", strip=True)


def extract_urls(body_text: str, body_html: str | None = None) -> list[str]:
    """Extract deduplicated, normalized absolute URLs from plain text and HTML bodies.

    Args:
        body_text: Plain text representation of email body.
        body_html: Raw HTML representation of email body, if present.

    Returns:
        List of distinct absolute URLs.
    """
    found_urls: list[str] = []

    # 1. Extract from plain text
    if body_text:
        for match in _URL_REGEX.finditer(body_text):
            raw_url = match.group(0).strip(".,;:?!")
            if raw_url.lower().startswith("www."):
                raw_url = f"http://{raw_url}"
            if raw_url.lower().startswith(("http://", "https://")):
                found_urls.append(raw_url)

    # 2. Extract from HTML body anchor tags
    if body_html:
        soup = BeautifulSoup(body_html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.lower().startswith(("http://", "https://")):
                found_urls.append(href)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_urls: list[str] = []
    for u in found_urls:
        parsed = urlparse(u)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            normalized = u.rstrip("/")
            if normalized not in seen:
                seen.add(normalized)
                unique_urls.append(u)

    return unique_urls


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
    if isinstance(raw_content, str):
        raw_bytes = raw_content.encode("utf-8", errors="replace")
    else:
        raw_bytes = raw_content

    msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)

    sender = str(msg.get("From", "") or "")
    recipient = str(msg.get("To", "") or "")
    subject = str(msg.get("Subject", "") or "")
    message_id = str(msg.get("Message-ID", "") or "")

    # Extract Received headers
    received_headers = [str(h) for h in msg.get_all("Received", [])]

    # Keep the topmost (newest, MTA-added) header value for duplicate names so
    # attacker-injected bottom headers (e.g. forged Authentication-Results) cannot overwrite it.
    headers_dict: dict[str, str] = {}
    seen_lower: set[str] = set()
    for key, val in msg.items():
        key_lower = key.lower()
        if key_lower not in seen_lower:
            seen_lower.add(key_lower)
            headers_dict[key] = str(val)

    # Extract body parts
    body_plain_parts: list[str] = []
    body_html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            cdispo = str(part.get("Content-Disposition", ""))
            if "attachment" in cdispo.lower():
                continue

            try:
                payload = part.get_payload(decode=True)
                if not payload:
                    continue
                charset = part.get_content_charset() or "utf-8"
                decoded = payload.decode(charset, errors="replace")

                if ctype == "text/plain":
                    body_plain_parts.append(decoded)
                elif ctype == "text/html":
                    body_html_parts.append(decoded)
            except Exception:
                continue
    else:
        ctype = msg.get_content_type()
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if ctype == "text/html":
                body_html_parts.append(decoded)
            else:
                body_plain_parts.append(decoded)

    plain_text = "\n".join(body_plain_parts).strip()
    html_text = "\n".join(body_html_parts).strip() if body_html_parts else None

    # If only HTML is present, derive plain text via BeautifulSoup
    if not plain_text and html_text:
        plain_text = html_to_text(html_text)

    # Extract URLs
    urls = extract_urls(plain_text, html_text)

    # Extract SPF/DKIM/DMARC authentication
    auth_result = extract_authentication_results(headers_dict)

    return ParsedEmail(
        message_id=message_id or None,
        sender=sender,
        recipient=recipient,
        subject=subject,
        body_plain=plain_text,
        body_html=html_text,
        extracted_urls=urls,
        received_headers=received_headers,
        auth=auth_result,
        headers=headers_dict,
    )
