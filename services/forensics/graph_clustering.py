"""NetworkX-based threat campaign graph and infrastructure clustering."""

import ipaddress
import logging
from typing import Any

import networkx as nx
import tldextract

from core.config import settings

logger = logging.getLogger(__name__)


def _extract_domain(text: str) -> str:
    """Safely extract registered domain without triggering deprecation warnings."""
    ext = tldextract.extract(text)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return text.lower()


class CampaignGraphClusterer:
    """Heterogeneous campaign graph connecting incidents, IP subnets, domains, and phishing URLs."""

    def __init__(self, persistence_path: str | None = None) -> None:
        self.persistence_path = persistence_path or settings.CAMPAIGN_GRAPH_PERSISTENCE_PATH
        self.graph = nx.Graph()

    def add_incident(
        self,
        incident_id: str,
        originating_ip: str | None,
        urls: list[str],
        sender_domain: str | None = None,
    ) -> None:
        """Add an incident and link its entities (IP, /24 subnet, domains, URLs) to the graph.

        Args:
            incident_id: Unique incident/message identifier.
            originating_ip: Resolved external sender IP.
            urls: Extracted candidate phishing URLs.
            sender_domain: Domain claimed in From header.
        """
        inc_node = f"incident:{incident_id}"
        self.graph.add_node(inc_node, type="incident", incident_id=incident_id)

        # 1. Originating IP and subnet linkage
        if originating_ip:
            ip_node = f"ip:{originating_ip}"
            self.graph.add_node(ip_node, type="ip", ip=originating_ip)
            self.graph.add_edge(inc_node, ip_node, relationship="sent_from")

            # Extract /24 IPv4 or /48 IPv6 subnet cluster
            try:
                ip_obj = ipaddress.ip_address(originating_ip)
                if ip_obj.version == 4:
                    subnet_str = str(ipaddress.ip_network(f"{originating_ip}/24", strict=False))
                else:
                    subnet_str = str(ipaddress.ip_network(f"{originating_ip}/48", strict=False))
                subnet_node = f"subnet:{subnet_str}"
                self.graph.add_node(subnet_node, type="subnet", subnet=subnet_str)
                self.graph.add_edge(ip_node, subnet_node, relationship="belongs_to_subnet")
            except ValueError:
                pass

        # 2. Sender domain linkage
        if sender_domain:
            reg_domain = _extract_domain(sender_domain)
            dom_node = f"domain:{reg_domain}"
            self.graph.add_node(dom_node, type="domain", domain=reg_domain)
            self.graph.add_edge(inc_node, dom_node, relationship="claims_sender_domain")

        # 3. Target URLs and landing domains
        for url in urls:
            url_node = f"url:{url}"
            self.graph.add_node(url_node, type="url", url=url)
            self.graph.add_edge(inc_node, url_node, relationship="contains_url")

            target_dom = _extract_domain(url)
            if target_dom:
                target_dom_node = f"domain:{target_dom}"
                self.graph.add_node(target_dom_node, type="domain", domain=target_dom)
                self.graph.add_edge(url_node, target_dom_node, relationship="hosted_on_domain")

    def find_campaign_cluster(self, incident_id: str) -> list[str]:
        """Find connected incident nodes sharing infrastructure (same subnet, registrar, or target URL).

        Args:
            incident_id: Identifier of incident to inspect.

        Returns:
            List of connected incident identifiers in the same campaign cluster.
        """
        target_node = f"incident:{incident_id}"
        if not self.graph.has_node(target_node):
            return [incident_id]

        connected_component = nx.node_connected_component(self.graph, target_node)
        related_incidents: list[str] = []
        for node in connected_component:
            if node.startswith("incident:"):
                inc_id = self.graph.nodes[node].get("incident_id") or node.replace("incident:", "")
                related_incidents.append(inc_id)

        return sorted(list(set(related_incidents)))

    def get_all_clusters(self) -> list[list[str]]:
        """Return all campaign clusters consisting of 2 or more related incidents."""
        clusters: list[list[str]] = []
        for component in nx.connected_components(self.graph):
            incident_nodes = [
                self.graph.nodes[n].get("incident_id") or n.replace("incident:", "")
                for n in component
                if n.startswith("incident:")
            ]
            if len(incident_nodes) > 1:
                clusters.append(sorted(incident_nodes))
        return clusters

    def get_cluster_details(self, incident_id: str) -> dict[str, Any]:
        """Return detailed forensic summary of the campaign cluster surrounding an incident."""
        target_node = f"incident:{incident_id}"
        if not self.graph.has_node(target_node):
            return {
                "incident_id": incident_id,
                "cluster_size": 1,
                "related_incidents": [incident_id],
                "subnets": [],
                "domains": [],
                "urls": [],
            }

        component = nx.node_connected_component(self.graph, target_node)
        incidents: list[str] = []
        subnets: list[str] = []
        domains: list[str] = []
        urls: list[str] = []

        for node in component:
            node_type = self.graph.nodes[node].get("type")
            if node_type == "incident":
                incidents.append(
                    self.graph.nodes[node].get("incident_id") or node.replace("incident:", "")
                )
            elif node_type == "subnet":
                subnets.append(self.graph.nodes[node].get("subnet", ""))
            elif node_type == "domain":
                domains.append(self.graph.nodes[node].get("domain", ""))
            elif node_type == "url":
                urls.append(self.graph.nodes[node].get("url", ""))

        return {
            "incident_id": incident_id,
            "cluster_size": len(incidents),
            "related_incidents": sorted(incidents),
            "subnets": sorted(list(set(s for s in subnets if s))),
            "domains": sorted(list(set(d for d in domains if d))),
            "urls": sorted(list(set(u for u in urls if u))),
        }
