"""Central chemistry definitions for polymer-aware contact detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from kinship.core.endpoints import MoleculeKind


@dataclass(frozen=True)
class ResidueChemistry:
    kind: MoleculeKind
    donors: frozenset[str] = field(default_factory=frozenset)
    acceptors: frozenset[str] = field(default_factory=frozenset)
    positive_atoms: frozenset[str] = field(default_factory=frozenset)
    negative_atoms: frozenset[str] = field(default_factory=frozenset)
    aromatic_rings: tuple[tuple[str, ...], ...] = ()
    hydrophobic_atoms: frozenset[str] = field(default_factory=frozenset)
    backbone_atoms: frozenset[str] = field(default_factory=frozenset)


class ChemistryRegistry:
    """Mutable registry used by detailed detectors and preparation."""

    def __init__(self) -> None:
        self._entries: dict[str, ResidueChemistry] = {}

    def register(self, names: Iterable[str], chemistry: ResidueChemistry) -> None:
        for name in names:
            self._entries[name.upper()] = chemistry

    def get(self, name: str) -> ResidueChemistry | None:
        return self._entries.get(name.upper())

    def kind_for(self, name: str) -> MoleculeKind:
        entry = self.get(name)
        return entry.kind if entry else MoleculeKind.OTHER

    @property
    def entries(self) -> Mapping[str, ResidueChemistry]:
        return dict(self._entries)


def _build_default_registry() -> ChemistryRegistry:
    registry = ChemistryRegistry()
    protein_backbone = frozenset({"N", "CA", "C", "O", "OXT"})
    registry.register(
        {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID",
         "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
         "TRP", "TYR", "VAL"},
        ResidueChemistry(kind=MoleculeKind.PROTEIN, backbone_atoms=protein_backbone),
    )
    registry.register(
        {"A", "DA", "ADE"},
        ResidueChemistry(
            kind=MoleculeKind.NUCLEIC_ACID,
            donors=frozenset({"N6"}),
            acceptors=frozenset({"N1", "N3", "N7"}),
            aromatic_rings=(("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),),
            backbone_atoms=frozenset({"P", "OP1", "OP2", "O3'", "O5'", "C3'", "C4'", "C5'"}),
        ),
    )
    registry.register(
        {"G", "DG", "GUA"},
        ResidueChemistry(
            kind=MoleculeKind.NUCLEIC_ACID,
            donors=frozenset({"N1", "N2"}),
            acceptors=frozenset({"O6", "N3", "N7"}),
            aromatic_rings=(("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4"),),
            backbone_atoms=frozenset({"P", "OP1", "OP2", "O3'", "O5'", "C3'", "C4'", "C5'"}),
        ),
    )
    registry.register(
        {"C", "DC", "CYT"},
        ResidueChemistry(
            kind=MoleculeKind.NUCLEIC_ACID,
            donors=frozenset({"N4"}),
            acceptors=frozenset({"O2", "N3"}),
            aromatic_rings=(("N1", "C2", "N3", "C4", "C5", "C6"),),
            backbone_atoms=frozenset({"P", "OP1", "OP2", "O3'", "O5'", "C3'", "C4'", "C5'"}),
        ),
    )
    registry.register(
        {"T", "DT", "THY", "U", "DU", "URA"},
        ResidueChemistry(
            kind=MoleculeKind.NUCLEIC_ACID,
            donors=frozenset({"N3"}),
            acceptors=frozenset({"O2", "O4"}),
            aromatic_rings=(("N1", "C2", "N3", "C4", "C5", "C6"),),
            backbone_atoms=frozenset({"P", "OP1", "OP2", "O3'", "O5'", "C3'", "C4'", "C5'"}),
        ),
    )
    registry.register(
        {"HOH", "WAT", "H2O", "SOL", "TIP3", "TIP4", "TIP5", "SPC", "OW"},
        ResidueChemistry(kind=MoleculeKind.WATER, donors=frozenset({"O", "OW"}), acceptors=frozenset({"O", "OW"})),
    )
    return registry


DEFAULT_CHEMISTRY = _build_default_registry()
