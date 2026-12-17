"""Autonomous web discovery for Software Engineer roles and freelance coding gigs."""

from src.discovery.base import DiscoveryConfig, DiscoveryResult, OpportunityProvider
from src.discovery.orchestrator import OpportunityDiscovery
from src.discovery.store import SeenOpportunityStore

__all__ = [
    "DiscoveryConfig",
    "DiscoveryResult",
    "OpportunityDiscovery",
    "OpportunityProvider",
    "SeenOpportunityStore",
]
