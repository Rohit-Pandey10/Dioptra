"""Received-header hop analysis and GeoIP enrichment."""

from typing import Any

from core.config import settings


class HopAnalyzer:
    """Analyzes email Received hop sequences to identify originating public IP

    and enrich with GeoIP metadata.
    """

    def __init__(self, geoip_db_path: str | None = None) -> None:
        self.geoip_db_path = geoip_db_path or settings.MAXMIND_DB_PATH

    def parse_hops(self, received_headers: list[str]) -> list[dict[str, Any]]:
        """Parse RFC 5321/5322 Received headers chronologically from source to destination.

        Args:
            received_headers: Raw Received header lines.

        Returns:
            List of dictionaries representing each transfer hop.
        """
        raise NotImplementedError("HopAnalyzer.parse_hops is not yet implemented.")

    def extract_originating_ip(self, received_headers: list[str]) -> str | None:
        """Traverse Received hops backwards to find the first non-private public IP address.

        Skips RFC 1918 private subnets, loopback (127.0.0.0/8), and link-local ranges.

        Args:
            received_headers: Raw Received header lines.

        Returns:
            Originating public IPv4/IPv6 string, or None if only internal hops exist.
        """
        raise NotImplementedError("HopAnalyzer.extract_originating_ip is not yet implemented.")

    def lookup_geoip(self, ip: str) -> dict[str, Any] | None:
        """Enrich an IP address with country, city, ASN, and organization data using MaxMind DB.

        Gracefully returns None if the database file is missing or unreadable.

        Args:
            ip: Public IP string.

        Returns:
            GeoIP metadata dictionary, or None on failure.
        """
        raise NotImplementedError("HopAnalyzer.lookup_geoip is not yet implemented.")
