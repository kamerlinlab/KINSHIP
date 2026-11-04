"""Central chemistry definitions for polymer-aware contact detection.

To add a custom protein residue, edit ``PROTEIN_RESIDUE_NAMES`` and the role
sets in this file. Atom names for the detailed salt-bridge, hydrogen-bond,
pi-pi, and cation-pi detectors live in ``kinship/contacts/detectors/``.
The step-by-step list is "Custom residue names" in
``examples/comprehensive_usage_guide.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from kinship.core.endpoints import MoleculeKind

PROTEIN_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

CANONICAL_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
# GROMACS protonation-state names. Histidine: GROMOS HISA/HISB/HISH and OPLS
# HISD/HISE/HISH are Nδ1-H, Nε2-H, and doubly protonated (+1), like AMBER
# HID/HIE/HIP. LYSH is protonated (+1) lysine and LYSN neutral lysine. CYSH is
# a free thiol and CYS2 a disulfide cysteine. ASPH and GLUH are neutral acids.
HISTIDINE_RESIDUES = frozenset({
    "HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP",
    "HISA", "HISB", "HISD", "HISE", "HISH",
})
CYSTEINE_RESIDUES = frozenset({"CYS", "CYX", "CYM", "CYSH", "CYS2"})
DISULFIDE_CYSTEINES = frozenset({"CYX", "CYS2"})
PHOSPHO_RESIDUES = frozenset({"SEP", "TPO", "PTR", "CSP"})
PROTEIN_RESIDUE_NAMES = CANONICAL_PROTEIN_RESIDUES | HISTIDINE_RESIDUES | CYSTEINE_RESIDUES | PHOSPHO_RESIDUES | frozenset({
    "LYN", "ARN", "ASH", "GLH", "AS4", "GL4", "LYSH", "LYSN", "ASPH", "GLUH",
})

SALT_POSITIVE_RESIDUES = frozenset({"LYS", "ARG", "HIP", "HSP", "LYSH", "HISH"})
SALT_NEGATIVE_RESIDUES = frozenset({
    "ASP", "GLU", "CYM", "AS4", "GL4",
}) | PHOSPHO_RESIDUES
CATIONIC_RESIDUES = frozenset({"LYS", "ARG", "HIP", "HSP", "LYSH", "HISH"})
AROMATIC_RESIDUES = frozenset({"TYR", "PHE", "TRP", "PTR"}) | HISTIDINE_RESIDUES
HYDROPHOBIC_RESIDUES = frozenset({
    "ALA", "VAL", "LEU", "ILE", "PRO", "PHE", "CYS", "CYX", "MET", "TRP", "CYSH", "CYS2",
})
POLAR_RESIDUES = frozenset({
    "SER", "THR", "ASN", "GLN", "CYS", "TYR", "ASH", "GLH", "CYSH", "ASPH", "GLUH",
}) | HISTIDINE_RESIDUES

PROTEIN_ONE_LETTER = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "CSP": "C",
    "LYN": "K", "ARN": "R",
    "LYSH": "K", "LYSN": "K", "CYSH": "C", "CYS2": "C",
    "HISA": "H", "HISB": "H", "HISD": "H", "HISE": "H", "HISH": "H",
    "ASPH": "D", "GLUH": "E",
    "ASH": "D", "AS4": "D", "GLH": "E", "GL4": "E",
    "SEP": "S", "TPO": "T", "PTR": "Y",
}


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
    registry.register(
        PROTEIN_RESIDUE_NAMES,
        ResidueChemistry(kind=MoleculeKind.PROTEIN, backbone_atoms=PROTEIN_BACKBONE_ATOMS),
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
