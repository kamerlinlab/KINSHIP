"""Interactions, their endpoints and types, contact results, and the network base class."""

from kinship.core.contact_result import ContactResult
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.core.interaction import Interaction, InteractionKey
from kinship.core.interaction_network import InteractionNetwork
from kinship.core.interaction_types import InteractionType

__all__ = [
    "ContactResult",
    "Endpoint",
    "Interaction",
    "InteractionKey",
    "InteractionNetwork",
    "InteractionType",
    "MoleculeKind",
]
