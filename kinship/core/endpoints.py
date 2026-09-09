"""
Molecule-neutral endpoint identities used throughout KINSHIP.

This is a more generic extension of the residue identities used in KIF/KIN.
Includes default nucleic acid, protein, and water names.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional


_WATER_NAMES = {"WAT", "HOH", "TIP3", "TIP4", "TIP5", "SOL", "H2O", "SPC", "OW"}
_WATER_SITE_NAMES = {"WCL"}
_NUCLEIC_NAMES = {
    "A", "C", "G", "T", "U", "DA", "DC", "DG", "DT", "DU",
    "ADE", "CYT", "GUA", "THY", "URA",
}
_PROTEIN_NAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID",
    "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
    "TRP", "TYR", "VAL",
}


class MoleculeKind(str, Enum):
    """Chemical class of an interaction endpoint."""

    PROTEIN = "protein"
    NUCLEIC_ACID = "nucleic_acid"
    LIGAND = "ligand"
    WATER = "water"
    WATER_SITE = "water_site"
    ION = "ion"
    OTHER = "other"

    @classmethod
    def from_name(
        cls,
        name: str,
        water_info: Optional[Mapping[str, Any]] = None,
    ) -> "MoleculeKind":
        normalized = name.upper()
        if normalized in _WATER_SITE_NAMES or (
            water_info and ("site_id" in water_info or "cluster_id" in water_info)
        ):
            return cls.WATER_SITE
        if normalized in _WATER_NAMES or (water_info and "water_id" in water_info):
            return cls.WATER
        if normalized in _NUCLEIC_NAMES:
            return cls.NUCLEIC_ACID
        if normalized in _PROTEIN_NAMES:
            return cls.PROTEIN
        return cls.OTHER


@dataclass(frozen=True)
class Endpoint:
    """Stable identity and optional physical description of one interaction endpoint."""

    kind: MoleculeKind
    name: str
    number: int | str
    chain: str = ""
    part: str = "whole"
    atom: Optional[str] = None
    sequence_position: Optional[int] = None
    coordinate: Optional[tuple[float, float, float]] = None
    attributes: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @classmethod
    def from_residue(
        cls,
        name: str,
        number: int | str,
        chain: str = "",
        part: str = "sc",
        water_info: Optional[Mapping[str, Any]] = None,
        *,
        kind: Optional[MoleculeKind] = None,
        atom: Optional[str] = None,
        sequence_position: Optional[int] = None,
        coordinate: Optional[tuple[float, float, float]] = None,
        attributes: Optional[Mapping[str, Any]] = None,
    ) -> "Endpoint":
        info = dict(water_info or {})
        extra = dict(attributes or {})
        merged = {**info, **extra}
        resolved_coordinate = coordinate
        if resolved_coordinate is None:
            raw = merged.get("coordinate", merged.get("center", merged.get("coordinates")))
            if raw is not None:
                resolved_coordinate = tuple(float(v) for v in raw)
        return cls(
            kind=kind or MoleculeKind.from_name(name, merged or None),
            name=name,
            number=number,
            chain=chain,
            part=part,
            atom=atom,
            sequence_position=sequence_position,
            coordinate=resolved_coordinate,
            attributes=merged,
        )

    @property
    def identity(self) -> tuple[str, str, int | str, str, Optional[str]]:
        return (self.kind.value, self.name, self.number, self.chain, self.atom)

    @property
    def label(self) -> str:
        chain = f"-{self.chain}" if self.chain else ""
        return f"{self.name}-{self.number}{chain}"

    def node_id(self) -> str:
        """Canonical NAME-NUM-CHAIN token used by graphs and residue-id parsers."""
        return f"{self.name}-{self.number}-{self.chain}"

    @property
    def is_water(self) -> bool:
        return self.kind in {MoleculeKind.WATER, MoleculeKind.WATER_SITE}

    @property
    def water_info(self) -> dict[str, Any]:
        return dict(self.attributes) if self.is_water else {}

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
    def from_dict(cls, value: Mapping[str, Any]) -> "Endpoint":
        coordinate = value.get("coordinate")
        return cls(
            kind=MoleculeKind(value.get("kind", MoleculeKind.OTHER.value)),
            name=str(value["name"]),
            number=value["number"],
            chain=str(value.get("chain", "")),
            part=str(value.get("part", "whole")),
            atom=value.get("atom"),
            sequence_position=value.get("sequence_position"),
            coordinate=tuple(float(v) for v in coordinate) if coordinate is not None else None,
            attributes=dict(value.get("attributes", {})),
        )
