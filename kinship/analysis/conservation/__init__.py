"""Conservation of contacts across structures by identity, and of water sites.

Homologs are compared by MSA column, or by structure, with ``KINNetwork.align``.
"""

from kinship.analysis.conservation.base import (
    ConservationRecord,
    ConservationResult,
)
from kinship.analysis.conservation.strategies import (
    IdentityConservation,
    SpatialSiteConservation,
)

__all__ = [
    "ConservationRecord",
    "ConservationResult",
    "IdentityConservation",
    "SpatialSiteConservation",
]
