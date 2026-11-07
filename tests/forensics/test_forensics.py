"""Unit and integration tests for decoupled forensics: hop analyzer, GeoIP, and campaign graph."""

from services.forensics.graph_clustering import CampaignGraphClusterer
from services.forensics.hop_analyzer import HopAnalyzer


def test_hop_analyzer_extract_originating_ip():
    analyzer = HopAnalyzer()

    # Sample Received headers in standard reverse-chronological order (top = final recipient)
    received_headers = [
        "from mail-relay.internal.corp (10.0.0.2) by mailbox.corp (10.0.0.1); Sat, 7 Nov 2026 10:00:00",
        "from mx.victim.com (192.168.1.50) by mail-relay.internal.corp (10.0.0.2); Sat, 7 Nov 2026 09:59:55",
        "from mail.attacker.net ([198.51.100.42]) by mx.victim.com with ESMTP; Sat, 7 Nov 2026 09:59:50",
        "from client.vpn.local (172.16.5.10) by mail.attacker.net (198.51.100.42); Sat, 7 Nov 2026 09:59:40",
    ]

    origin_ip = analyzer.extract_originating_ip(received_headers)
    assert origin_ip == "198.51.100.42"


def test_hop_analyzer_all_private():
    analyzer = HopAnalyzer()
    internal_headers = [
        "from localhost (127.0.0.1) by internal (10.0.0.1)",
        "from workstation (192.168.0.5) by server (10.0.0.2)",
    ]
    origin_ip = analyzer.extract_originating_ip(internal_headers)
    assert origin_ip is None


def test_geoip_graceful_missing_db():
    analyzer = HopAnalyzer(geoip_db_path="/nonexistent/path/GeoLite2-City.mmdb")
    result = analyzer.lookup_geoip("198.51.100.42")
    # Must fail gracefully without raising an exception
    assert result is None


def test_campaign_graph_clustering():
    clusterer = CampaignGraphClusterer()

    # Incident 1: Sender in subnet 198.51.100.0/24 with URL phishing-portal.com
    clusterer.add_incident(
        incident_id="inc-1",
        originating_ip="198.51.100.10",
        urls=["http://phishing-portal.com/login"],
        sender_domain="spoofed-bank.com",
    )

    # Incident 2: Different sender IP in SAME /24 subnet, different URL
    clusterer.add_incident(
        incident_id="inc-2",
        originating_ip="198.51.100.25",
        urls=["http://payment-update.net/auth"],
        sender_domain="other-sender.org",
    )

    # Incident 3: Completely different IP subnet (203.0.113.88), but links to SAME domain phishing-portal.com
    clusterer.add_incident(
        incident_id="inc-3",
        originating_ip="203.0.113.88",
        urls=["http://phishing-portal.com/verify"],
        sender_domain="spoofed-bank.com",
    )

    # Incident 4: Completely unrelated incident
    clusterer.add_incident(
        incident_id="inc-4",
        originating_ip="192.0.2.77",
        urls=["http://legitimate-newsletter.org/home"],
        sender_domain="newsletter.org",
    )

    # Check cluster for inc-1: should connect inc-1, inc-2 (via subnet) and inc-3 (via domain & sender)
    cluster_inc1 = clusterer.find_campaign_cluster("inc-1")
    assert "inc-1" in cluster_inc1
    assert "inc-2" in cluster_inc1
    assert "inc-3" in cluster_inc1
    assert "inc-4" not in cluster_inc1

    all_clusters = clusterer.get_all_clusters()
    assert len(all_clusters) == 1
    assert set(all_clusters[0]) == {"inc-1", "inc-2", "inc-3"}

    details = clusterer.get_cluster_details("inc-1")
    assert details["cluster_size"] == 3
    assert "198.51.100.0/24" in details["subnets"]
    assert "phishing-portal.com" in details["domains"]
