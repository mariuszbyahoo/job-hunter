"""Autonomous web discovery for Software Engineer roles and freelance coding gigs."""

from src.discovery.base import DiscoveryConfig, DiscoveryResult, OpportunityProvider
from src.discovery.deduplicator import DuplicateMatch, NearDuplicateDetector, OpportunityFingerprint
from src.discovery.orchestrator import OpportunityDiscovery
from src.discovery.query_expander import QueryExpander, QueryExpansionError
from src.discovery.store import SeenOpportunityStore

__all__ = [
    "DiscoveryConfig",
    "DiscoveryResult",
    "DuplicateMatch",
    "NearDuplicateDetector",
    "OpportunityDiscovery",
    "OpportunityFingerprint",
    "QueryExpander",
    "QueryExpansionError",
    "OpportunityProvider",
    "SeenOpportunityStore",
]
