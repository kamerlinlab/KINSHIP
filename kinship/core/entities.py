"""Molecule-neutral endpoint identities used throughout KINSHIP."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional


class EntityKind(str, Enum):
    """Kinds of entities that may participate in an interaction."""

    PROTEIN = "protein"
    NUCLEIC_ACID = "nucleic_acid"
    LIGAND = "ligand"
    WATER = "water"
    WATER_SITE = "water_site"
    ION = "ion"
    OTHER = "other"


@dataclass(frozen=True)
class EntityRef:
    """Stable identity and optional physical description of one endpoint."""

    kind: EntityKind
    name: str
    number: int | str
    chain: str = ""
    part: str = "whole"
    atom: Optional[str] = None
    sequence_position: Optional[int] = None
    coordinate: Optional[tuple[float, float, float]] = None
    attributes: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def identity(self) -> tuple[str, str, int | str, str, Optional[str]]:
        return (self.kind.value, self.name, self.number, self.chain, self.atom)

    @property
    def label(self) -> str:
        chain = f"-{self.chain}" if self.chain else ""
        return f"{self.name}-{self.number}{chain}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "name": self.name,
            "number": self.number,
            "chain": self.chain,
            "part": self.part,
            "atom": self.atom,
            "sequence_position": self.sequence_position,
            "coordinate": list(self.coordinate) if self.coordinate is not None else None,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EntityRef":
        coordinate = value.get("coordinate")
        return cls(
            kind=EntityKind(value.get("kind", EntityKind.OTHER.value)),
            name=str(value["name"]),
            number=value["number"],
            chain=str(value.get("chain", "")),
            part=str(value.get("part", "whole")),
            atom=value.get("atom"),
            sequence_position=value.get("sequence_position"),
            coordinate=tuple(float(v) for v in coordinate) if coordinate is not None else None,
            attributes=dict(value.get("attributes", {})),
        )
