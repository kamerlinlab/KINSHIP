"""Conservation of contacts across structures: by identity, MSA position, structural mapping, or water site."""

from kinship.analysis.conservation.base import (
    ConservationRecord,
    ConservationResult,
)
from kinship.analysis.conservation.strategies import (
    IdentityConservation,
    SequenceConservation,
    SpatialSiteConservation,
    StructuralConservation,
)

__all__ = [
    "ConservationRecord",
    "ConservationResult",
    "IdentityConservation",
    "SequenceConservation",
    "StructuralConservation",
    "SpatialSiteConservation",
]
