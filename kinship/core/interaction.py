"""Canonical molecule-neutral interaction model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint


@dataclass(frozen=True)
class InteractionKey:
    """Canonical order-independent identity for an interaction edge."""
    endpoint1: tuple
    endpoint2: tuple
    interaction_type: str
    part1: str
    part2: str

    @classmethod
    def from_interaction(cls, interaction: "Interaction") -> "InteractionKey":
        first = (interaction.endpoint1.identity, interaction.endpoint1.part)
        second = (interaction.endpoint2.identity, interaction.endpoint2.part)
        if repr(first) > repr(second):
            first, second = second, first
        return cls(first[0], second[0], interaction.interaction_type.value, first[1], second[1])

    def to_token(self) -> str:
        a = "|".join(str(value) for value in self.endpoint1)
        b = "|".join(str(value) for value in self.endpoint2)
        return f"{a}::{b}::{self.interaction_type}::{self.part1}-{self.part2}"


@dataclass
class Interaction:
    """An interaction between any two molecular or spatial endpoints."""

    endpoint1: Endpoint
    endpoint2: Endpoint
    interaction_type: InteractionType
    distance: float = 0.0
    occupancy: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.interaction_type = InteractionType(self.interaction_type)
        self.distance = float(self.distance)
        self.occupancy = float(self.occupancy)
        self.metadata = dict(self.metadata or {})

    @property
    def key(self) -> InteractionKey:
        return InteractionKey.from_interaction(self)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Interaction) and self.key == other.key

    def to_string(self) -> str:
        return (
            f"{self.endpoint1.name}{self.endpoint1.number} "
            f"{self.endpoint2.name}{self.endpoint2.number} "
            f"{self.interaction_type.to_string()} "
            f"{self.endpoint1.part}-{self.endpoint2.part}"
        )

    def to_label(self) -> str:
        type_map = {
            InteractionType.SALT_BRIDGE: "Saltbr",
            InteractionType.HBOND: "Hbond",
            InteractionType.HYDROPHOBIC: "Hydrophobic",
            InteractionType.PI_PI: "PiPi",
            InteractionType.CATION_PI: "CationPi",
            InteractionType.VDW: "Other",
        }
        type_str = type_map.get(self.interaction_type, self.interaction_type.value)
        return (
            f"{self.endpoint1.number}{self.endpoint1.name} "
            f"{self.endpoint2.number}{self.endpoint2.name} {type_str}"
        )

    def to_key(self) -> Tuple[str, str, str]:
        return (self.endpoint1.label, self.endpoint2.label, self.interaction_type)
