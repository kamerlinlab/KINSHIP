"""Canonical molecule-neutral interaction model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from kinship.contacts.interaction_types import InteractionType
from kinship.core.entities import EntityKind, EntityRef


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


def infer_entity_kind(name: str, water_info: Optional[Mapping[str, Any]] = None) -> EntityKind:
    normalized = name.upper()
    if normalized in _WATER_SITE_NAMES or (water_info and ("site_id" in water_info or "cluster_id" in water_info)):
        return EntityKind.WATER_SITE
    if normalized in _WATER_NAMES or water_info:
        return EntityKind.WATER
    if normalized in _NUCLEIC_NAMES:
        return EntityKind.NUCLEIC_ACID
    if normalized in _PROTEIN_NAMES:
        return EntityKind.PROTEIN
    return EntityKind.OTHER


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


@dataclass(init=False)
class Interaction:
    """An interaction between any two molecular or spatial entities."""

    endpoint1: EntityRef
    endpoint2: EntityRef
    interaction_type: InteractionType
    distance: float
    occupancy: float
    metadata: Dict[str, Any]

    def __init__(
        self,
        endpoint1: Optional[EntityRef] = None,
        endpoint2: Optional[EntityRef] = None,
        interaction_type: Optional[InteractionType] = None,
        *,
        distance: float = 0.0,
        occupancy: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        res1_name: Optional[str] = None,
        res1_num: Optional[int] = None,
        res2_name: Optional[str] = None,
        res2_num: Optional[int] = None,
        res1_part: str = "sc",
        res2_part: str = "sc",
        chain1: str = "",
        chain2: str = "",
        res1_water_info: Optional[Dict[str, Any]] = None,
        res2_water_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        if endpoint1 is None:
            if res1_name is None or res1_num is None:
                raise TypeError("endpoint1 or res1_name/res1_num is required")
            endpoint1 = self._legacy_endpoint(
                res1_name, res1_num, chain1, res1_part, res1_water_info
            )
        if endpoint2 is None:
            if res2_name is None or res2_num is None:
                raise TypeError("endpoint2 or res2_name/res2_num is required")
            endpoint2 = self._legacy_endpoint(
                res2_name, res2_num, chain2, res2_part, res2_water_info
            )
        if interaction_type is None:
            raise TypeError("interaction_type is required")
        self.endpoint1 = endpoint1
        self.endpoint2 = endpoint2
        self.interaction_type = InteractionType(interaction_type)
        self.distance = float(distance)
        self.occupancy = float(occupancy)
        self.metadata = dict(metadata or {})

    @staticmethod
    def _legacy_endpoint(
        name: str,
        number: int,
        chain: str,
        part: str,
        water_info: Optional[Mapping[str, Any]],
    ) -> EntityRef:
        info = dict(water_info or {})
        coordinate = info.get("coordinate", info.get("center", info.get("coordinates")))
        if coordinate is not None:
            coordinate = tuple(float(v) for v in coordinate)
        return EntityRef(
            kind=infer_entity_kind(name, info),
            name=name,
            number=number,
            chain=chain,
            part=part,
            coordinate=coordinate,
            attributes=info,
        )

    @property
    def key(self) -> InteractionKey:
        return InteractionKey.from_interaction(self)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Interaction) and self.key == other.key

    @property
    def res1_name(self) -> str:
        return self.endpoint1.name

    @property
    def res1_num(self) -> int | str:
        return self.endpoint1.number

    @property
    def res2_name(self) -> str:
        return self.endpoint2.name

    @property
    def res2_num(self) -> int | str:
        return self.endpoint2.number

    @property
    def res1_part(self) -> str:
        return self.endpoint1.part

    @property
    def res2_part(self) -> str:
        return self.endpoint2.part

    @property
    def chain1(self) -> str:
        return self.endpoint1.chain

    @property
    def chain2(self) -> str:
        return self.endpoint2.chain

    @property
    def res1_water_info(self) -> Dict[str, Any]:
        return dict(self.endpoint1.attributes) if self.endpoint1.kind in {EntityKind.WATER, EntityKind.WATER_SITE} else {}

    @property
    def res2_water_info(self) -> Dict[str, Any]:
        return dict(self.endpoint2.attributes) if self.endpoint2.kind in {EntityKind.WATER, EntityKind.WATER_SITE} else {}

    def to_string(self) -> str:
        return (
            f"{self.res1_name}{self.res1_num} {self.res2_name}{self.res2_num} "
            f"{self.interaction_type.to_string()} {self.res1_part}-{self.res2_part}"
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
        return f"{self.res1_num}{self.res1_name} {self.res2_num}{self.res2_name} {type_str}"

    def to_key(self) -> Tuple[str, str, str]:
        return (self.endpoint1.label, self.endpoint2.label, self.interaction_type)

    @property
    def residue_pair(self) -> Tuple[int | str, int | str]:
        return tuple(sorted((self.res1_num, self.res2_num), key=str))
