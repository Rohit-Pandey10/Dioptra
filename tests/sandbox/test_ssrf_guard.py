"""Unit tests for the SSRF protection guard (pure function, no browser needed)."""

import socket
from unittest.mock import patch

from services.tier2_sandbox.playwright_worker import is_ssrf_safe


def test_ssrf_loopback_ip():
    """Verify loopback IPv4 is strictly blocked."""
    assert not is_ssrf_safe("http://127.0.0.1")
    assert not is_ssrf_safe("http://127.0.0.1:8080/admin")
    assert not is_ssrf_safe("http://127.1.2.3")


def test_ssrf_cloud_metadata():
    """Verify AWS/GCP/Azure link-local metadata IP (169.254.169.254) is blocked."""
    assert not is_ssrf_safe("http://169.254.169.254")
    assert not is_ssrf_safe("http://169.254.169.254/latest/meta-data")
    assert not is_ssrf_safe("http://169.254.1.1")


def test_ssrf_localhost_names():
    """Verify localhost domain and aliases are blocked."""
    assert not is_ssrf_safe("http://localhost")
    assert not is_ssrf_safe("http://localhost:8000")
    assert not is_ssrf_safe("http://test.localhost")


def test_ssrf_private_rfc1918_ips():
    """Verify RFC 1918 private subnets are blocked."""
    assert not is_ssrf_safe("http://10.0.0.1")
    assert not is_ssrf_safe("http://10.254.254.254")
    assert not is_ssrf_safe("http://172.16.0.1")
    assert not is_ssrf_safe("http://172.31.255.255")
    assert not is_ssrf_safe("http://192.168.1.1")
    assert not is_ssrf_safe("http://192.168.100.50:3000")


def test_ssrf_ipv6_disallowed():
    """Verify IPv6 loopback (::1) and unique local addresses (fc00::/7) are blocked."""
    assert not is_ssrf_safe("http://[::1]")
    assert not is_ssrf_safe("http://[fc00::1]")
    assert not is_ssrf_safe("http://[fe80::1]")


def test_ssrf_non_http_schemes():
    """Verify non-http(s) schemes like file://, gopher://, ftp:// are blocked."""
    assert not is_ssrf_safe("file:///etc/passwd")
    assert not is_ssrf_safe("file:///C:/Windows/win.ini")
    assert not is_ssrf_safe("gopher://127.0.0.1:70")
    assert not is_ssrf_safe("ftp://example.com/file")
    assert not is_ssrf_safe("data:text/html,<html></html>")
    assert not is_ssrf_safe("javascript:alert(1)")


def test_ssrf_hostname_resolving_to_private_ip():
    """Verify that a public-looking hostname that resolves to a private IP is blocked."""
    # Mock socket.getaddrinfo to simulate a DNS rebinding / internal resolution attack
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.10.10.10", 80))]
    with patch("socket.getaddrinfo", return_value=fake_addr_info):
        assert not is_ssrf_safe("http://internal-payroll.fake-domain.com/login")


def test_ssrf_hostname_resolving_to_metadata_ip():
    """Verify that a domain resolving to 169.254.169.254 is blocked."""
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
    with patch("socket.getaddrinfo", return_value=fake_addr_info):
        assert not is_ssrf_safe("http://attacker-controlled-cname.com")


def test_ssrf_allow_localhost_flag_for_fixtures():
    """Verify allow_localhost=True only bypasses loopback for controlled unit testing."""
    # When allow_localhost=True, loopback is allowed
    assert is_ssrf_safe("http://127.0.0.1:8000/page", allow_localhost=True)
    assert is_ssrf_safe("http://localhost:8000/page", allow_localhost=True)

    # But private IP and metadata IP remain strictly blocked even with allow_localhost=True
    assert not is_ssrf_safe("http://10.0.0.1/page", allow_localhost=True)
    assert not is_ssrf_safe("http://169.254.169.254/page", allow_localhost=True)
    assert not is_ssrf_safe("file:///etc/passwd", allow_localhost=True)


def test_ssrf_public_domain():
    """Verify that normal public domains with public IPs pass."""
    fake_addr_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]
    with patch("socket.getaddrinfo", return_value=fake_addr_info):
        assert is_ssrf_safe("https://example.com/index.html")
        assert is_ssrf_safe("http://example.org:8080/test")
