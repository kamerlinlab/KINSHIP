"""Init file for core module."""

from kinship.core.interaction_network import InteractionNetwork
from kinship.core.entities import EntityKind, EntityRef
from kinship.core.interaction import Interaction, InteractionKey
from kinship.core.kinship_network import KINSHIPNetwork

__all__ = [
    "InteractionNetwork",
    "EntityKind",
    "EntityRef",
    "Interaction",
    "InteractionKey",
    "KINSHIPNetwork",
]
