"""NetworkX-based threat campaign graph and infrastructure clustering."""

import networkx as nx

from core.config import settings


class CampaignGraphClusterer:
    """Bipartite/heterogeneous campaign graph connecting IP subnets, domains, and phishing URLs."""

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
        raise NotImplementedError("CampaignGraphClusterer.add_incident is not yet implemented.")

    def find_campaign_cluster(self, incident_id: str) -> list[str]:
        """Find connected incident nodes sharing infrastructure (same subnet, registrar, or target URL).

        Args:
            incident_id: Identifier of incident to inspect.

        Returns:
            List of connected incident identifiers in the same component.
        """
        raise NotImplementedError(
            "CampaignGraphClusterer.find_campaign_cluster is not yet implemented."
        )

    def get_all_clusters(self) -> list[list[str]]:
        """Return all connected components (campaign clusters) in the graph."""
        raise NotImplementedError("CampaignGraphClusterer.get_all_clusters is not yet implemented.")
