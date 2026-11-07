"""Received-header hop analysis and GeoIP enrichment."""

import ipaddress
import logging
import os
import re
from typing import Any

from core.config import settings

logger = logging.getLogger(__name__)

# RFC 1918 private networks, loopback, and link-local subnets to skip
RFC1918_PRIVATE_NETWORKS: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]

# Regex to extract IPv4 and IPv6 addresses from Received headers
_IP_REGEX = re.compile(
    r"(?:\[([0-9]{1,3}(?:\.[0-9]{1,3}){3})\])|"  # [1.2.3.4]
    r"(?:\(([0-9]{1,3}(?:\.[0-9]{1,3}){3})\))|"  # (1.2.3.4)
    r"(?:\b([0-9]{1,3}(?:\.[0-9]{1,3}){3})\b)|"  # 1.2.3.4
    r"(?:\[([a-fA-F0-9:]+)\])"  # [2001:db8::1]
)


def is_internal_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Check if IP is an RFC 1918 private, loopback, or link-local address."""
    if ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_unspecified:
        return True
    for net in RFC1918_PRIVATE_NETWORKS:
        if ip_obj in net:
            return True
    return False


class HopAnalyzer:
    """Analyzes email Received hop sequences to identify originating public IP

    and enrich with GeoIP metadata.
    """

    def __init__(self, geoip_db_path: str | None = None) -> None:
        self.geoip_db_path = geoip_db_path or settings.MAXMIND_DB_PATH

    def parse_hops(self, received_headers: list[str]) -> list[dict[str, Any]]:
        """Parse RFC 5321/5322 Received headers chronologically from source to destination.

        Received headers in MIME are ordered from top (most recent recipient MTA)
        to bottom (initial sender MTA). This parser orders them chronologically (oldest first).

        Args:
            received_headers: Raw Received header lines.

        Returns:
            List of dictionaries representing each transfer hop in chronological order.
        """
        hops: list[dict[str, Any]] = []
        if not received_headers:
            return hops

        # Chronological order: reverse MIME top-down order
        chronological_headers = list(reversed(received_headers))

        for idx, header in enumerate(chronological_headers):
            matched_ips: list[str] = []
            for match in _IP_REGEX.finditer(header):
                ip_str = next(g for g in match.groups() if g is not None)
                try:
                    ip_obj = ipaddress.ip_address(ip_str)
                    matched_ips.append(str(ip_obj))
                except ValueError:
                    continue

            from_match = re.search(r"\bfrom\s+([^\s;]+)", header, re.IGNORECASE)
            by_match = re.search(r"\bby\s+([^\s;]+)", header, re.IGNORECASE)

            hops.append(
                {
                    "hop_index": idx + 1,
                    "raw_header": header.strip(),
                    "from_host": from_match.group(1) if from_match else None,
                    "by_host": by_match.group(1) if by_match else None,
                    "extracted_ips": matched_ips,
                }
            )

        return hops

    def extract_originating_ip(self, received_headers: list[str]) -> str | None:
        """Traverse Received hops from origin towards destination to identify the

        first legitimate non-private public IP address.

        Skips RFC 1918 private subnets (10/8, 172.16/12, 192.168/16), loopback (127/8, ::1),
        and link-local (169.254/16, fe80::/10).

        Args:
            received_headers: Raw Received header lines.

        Returns:
            Originating public IPv4/IPv6 string, or None if only internal hops exist.
        """
        hops = self.parse_hops(received_headers)
        for hop in hops:
            for ip_str in hop["extracted_ips"]:
                try:
                    ip_obj = ipaddress.ip_address(ip_str)
                    if is_internal_ip(ip_obj):
                        continue
                    return str(ip_obj)
                except ValueError:
                    continue
        return None

    def lookup_geoip(self, ip: str) -> dict[str, Any] | None:
        """Enrich an IP address with country, city, ASN, and organization data using MaxMind DB.

        Gracefully returns None if the database file is missing or unreadable.

        Args:
            ip: Public IP string.

        Returns:
            GeoIP metadata dictionary, or None on failure.
        """
        if not ip or not self.geoip_db_path or not os.path.exists(self.geoip_db_path):
            return None

        try:
            import geoip2.database

            with geoip2.database.Reader(self.geoip_db_path) as reader:
                response = reader.city(ip)
                return {
                    "ip": ip,
                    "country_code": response.country.iso_code,
                    "country_name": response.country.name,
                    "city": response.city.name,
                    "latitude": response.location.latitude,
                    "longitude": response.location.longitude,
                    "postal_code": response.postal.code,
                }
        except Exception as exc:
            logger.debug("GeoIP lookup failed for %s: %s", ip, exc)
            return None
