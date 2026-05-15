"""Multimodal identity resolution API package."""

from identity_resolution.models import ClusterType, EvidenceKind, EvidenceStatus
from identity_resolution.registry import IdentityRegistry
from identity_resolution.resolver import IdentityResolver

__all__ = [
    "ClusterType",
    "EvidenceKind",
    "EvidenceStatus",
    "IdentityRegistry",
    "IdentityResolver",
]
