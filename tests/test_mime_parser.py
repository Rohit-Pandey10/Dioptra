"""Tests for MIME email parser and authentication header analysis."""

from services.parser.header_auth import extract_authentication_results, verify_dmarc
from services.parser.mime_parser import extract_urls, parse_mime_email

SAMPLE_EML = """From: Security Team <security@bank-alert.com>
To: target.user@corporate.org
Subject: URGENT: Verify your credentials now
Message-ID: <msg-20261107-001@bank-alert.com>
Date: Sat, 07 Nov 2026 12:00:00 +0000
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="BOUNDARY123"
Received: from mx.corporate.org (mx.corp [192.168.1.10]) by mail.corp; Sat, 07 Nov 2026 12:00:05 +0000
Received: from relay.sender.net ([198.51.100.99]) by mx.corporate.org; Sat, 07 Nov 2026 12:00:02 +0000
Authentication-Results: mx.corporate.org; spf=fail smtp.mailfrom=bank-alert.com; dkim=fail header.d=bank-alert.com; dmarc=fail

--BOUNDARY123
Content-Type: text/plain; charset="utf-8"

Your banking account has been suspended due to suspicious activity.
Please visit http://bank-alert.com/reactivate to verify your account immediately.

--BOUNDARY123
Content-Type: text/html; charset="utf-8"

<html>
<body>
<p>Your banking account has been suspended.</p>
<p>Please <a href="http://bank-alert.com/reactivate">click here</a> to unlock.</p>
</body>
</html>
--BOUNDARY123--
"""


def test_parse_mime_email():
    parsed = parse_mime_email(SAMPLE_EML)

    assert "security@bank-alert.com" in parsed.sender
    assert parsed.recipient == "target.user@corporate.org"
    assert "URGENT" in parsed.subject
    assert parsed.message_id == "<msg-20261107-001@bank-alert.com>"
    assert "suspended" in parsed.body_plain.lower()
    assert parsed.body_html is not None
    assert len(parsed.extracted_urls) == 1
    assert "bank-alert.com/reactivate" in parsed.extracted_urls[0]
    assert len(parsed.received_headers) == 2
    assert parsed.auth.spf == "fail"
    assert parsed.auth.dkim == "fail"
    assert parsed.auth.dmarc == "fail"


def test_extract_urls():
    plain = "Check this link: https://portal.safe.com/login and http://test.org."
    html = '<p><a href="https://portal.safe.com/login">Portal</a> and <a href="http://another.com">Other</a></p>'

    urls = extract_urls(plain, html)
    assert "https://portal.safe.com/login" in urls
    assert "http://test.org" in urls
    assert "http://another.com" in urls
    # Ensure deduplicated
    assert len(urls) == 3


def test_extract_authentication_results():
    headers = {
        "Authentication-Results": "mx.google.com; dkim=pass header.i=@legit.com; spf=pass smtp.mailfrom=legit.com; dmarc=pass",
        "From": "billing@legit.com",
    }
    auth = extract_authentication_results(headers)
    assert auth.spf == "pass"
    assert auth.dkim == "pass"
    assert auth.dkim_domain == "legit.com"
    assert auth.dmarc == "pass"
    assert auth.dmarc_aligned is True


def test_forged_bottom_auth_results_does_not_overwrite_mta_header():
    """Topmost (receiving MTA) Authentication-Results must win over attacker-forged bottom header."""
    forged_eml = (
        "Authentication-Results: mx.corp.org; spf=fail; dkim=fail; dmarc=fail\n"
        "From: billing@legit.com\n"
        "To: victim@corp.org\n"
        "Subject: Invoice\n"
        "Authentication-Results: forged.attacker; spf=pass smtp.mailfrom=legit.com; dkim=pass header.d=legit.com; dmarc=pass\n"
        "\n"
        "Body text\n"
    )
    parsed = parse_mime_email(forged_eml)
    assert parsed.auth.spf == "fail"
    assert parsed.auth.dkim == "fail"
    assert parsed.auth.dmarc == "fail"
    assert parsed.auth.dmarc_aligned is False


def test_verify_dmarc_rejects_substring_domain_spoofing():
    """evilpaypal.com must never align with paypal.com."""
    spoofed_dkim = verify_dmarc("evilpaypal.com", "fail", "pass", dkim_domain="paypal.com")
    assert spoofed_dkim["aligned"] is False
    assert spoofed_dkim["status"] == "fail"

    spoofed_spf = verify_dmarc("paypal.com", "pass", "fail", spf_domain="evilpaypal.com")
    assert spoofed_spf["aligned"] is False
    assert spoofed_spf["status"] == "fail"

    valid_subdomain = verify_dmarc("mail.paypal.com", "fail", "pass", dkim_domain="paypal.com")
    assert valid_subdomain["aligned"] is True
    assert valid_subdomain["status"] == "pass"
