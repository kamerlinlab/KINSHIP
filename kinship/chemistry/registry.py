"""Central chemistry definitions for polymer-aware contact detection.

To add a custom protein residue, list it in ``custom_residues.py`` next to
this file; do not edit this one. Its entries are merged into the name sets
below and into the detector atom tables in ``kinship/contacts/detectors/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, MutableMapping

from kinship.chemistry.custom_residues import CUSTOM_RESIDUES as _LISTED_CUSTOM_RESIDUES
from kinship.chemistry.residue_spec import (
    check_custom_residues,
    merge_custom_atoms,
    resolve_role_sets,
)
from kinship.core.endpoints import WATER_OXYGEN_NAMES, MoleculeKind

# C-terminal carboxylate oxygens besides O: OXT (PDB, AMBER), O1/O2 (GROMACS),
# OC1/OC2 and OT1/OT2 (CHARMM, GROMOS).
C_TERMINAL_OXYGENS = frozenset({"OXT", "O1", "O2", "OC1", "OC2", "OT1", "OT2"})
PROTEIN_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"}) | C_TERMINAL_OXYGENS
# Hydrogens of a charged N-terminus (NH3+, or NH2+ of an N-terminal proline):
# H1-H3 (AMBER, GROMACS), HT1-HT3 (CHARMM), HN1-HN3. A protein residue with
# one of them is an N-terminus, and its N is a positive salt-bridge partner.
N_TERMINAL_HYDROGENS = frozenset({"H1", "H2", "H3", "HT1", "HT2", "HT3", "HN1", "HN2", "HN3"})
# Main-chain atoms that label a protein (or water) atom ``mc``.
MAIN_CHAIN_PART_ATOMS = frozenset({"N", "O"}) | C_TERMINAL_OXYGENS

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
# MSE is selenomethionine; CSS is S-mercaptocysteine.
PROTEIN_RESIDUE_NAMES = CANONICAL_PROTEIN_RESIDUES | HISTIDINE_RESIDUES | CYSTEINE_RESIDUES | PHOSPHO_RESIDUES | frozenset({
    "LYN", "ARN", "ASH", "GLH", "AS4", "GL4", "LYSH", "LYSN", "ASPH", "GLUH", "MSE", "CSS",
})

SALT_POSITIVE_RESIDUES = frozenset({"LYS", "ARG", "HIP", "HSP", "LYSH", "HISH"})
SALT_NEGATIVE_RESIDUES = frozenset({
    "ASP", "GLU", "CYM", "AS4", "GL4",
}) | PHOSPHO_RESIDUES
CATIONIC_RESIDUES = frozenset({"LYS", "ARG", "HIP", "HSP", "LYSH", "HISH"})
AROMATIC_RESIDUES = frozenset({"TYR", "PHE", "TRP", "PTR"}) | HISTIDINE_RESIDUES
HYDROPHOBIC_RESIDUES = frozenset({
    "ALA", "VAL", "LEU", "ILE", "PRO", "PHE", "CYS", "CYX", "MET", "MSE", "TRP", "CYSH", "CYS2",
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
    "MSE": "M", "CSS": "C",
}


@dataclass(frozen=True)
class ResidueChemistry:
    """Atom roles of one residue type, by atom name.

    ``donor_hydrogens`` pairs each donor with the names of its hydrogens, and
    ``halogen_donors`` each halogen-bond donor (Cl, Br, I) with its carbon.
    Detectors use these records for nucleic acids and named ligands; protein
    atom roles live in the detector tables.
    """

    kind: MoleculeKind
    donors: frozenset[str] = field(default_factory=frozenset)
    acceptors: frozenset[str] = field(default_factory=frozenset)
    positive_atoms: frozenset[str] = field(default_factory=frozenset)
    negative_atoms: frozenset[str] = field(default_factory=frozenset)
    aromatic_rings: tuple[tuple[str, ...], ...] = ()
    hydrophobic_atoms: frozenset[str] = field(default_factory=frozenset)
    backbone_atoms: frozenset[str] = field(default_factory=frozenset)
    sugar_atoms: frozenset[str] = field(default_factory=frozenset)
    donor_hydrogens: tuple[tuple[str, tuple[str, ...]], ...] = ()
    halogen_donors: tuple[tuple[str, str], ...] = ()
    metal_atoms: frozenset[str] = field(default_factory=frozenset)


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


# A nucleotide's parts: phosphate backbone ``bb`` (phosphorus, its oxygens, and
# the linking O5' and O3'), sugar ``su`` (the ribose ring, C5', and O2'), and
# base ``bs`` (every other atom). Backbone and sugar donors and acceptors pair
# with proteins but not in base pairs.
NUCLEIC_BACKBONE_ATOMS = frozenset({
    "P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5'", "O3'",
})
NUCLEIC_SUGAR_ATOMS = frozenset({"C5'", "C4'", "O4'", "C3'", "C2'", "O2'", "C1'"})
_PHOSPHATE_OXYGENS = frozenset({"OP1", "OP2", "OP3", "O1P", "O2P", "O3P"})
_BACKBONE_ACCEPTORS = _PHOSPHATE_OXYGENS | {"O5'", "O4'", "O3'", "O2'"}
# RNA 2'-hydroxyl (absent from DNA) and the 5'- and 3'-terminal hydroxyls,
# AMBER names first, then CHARMM. A linked O5' or O3' has no hydrogen and is
# skipped. CHARMM names the RNA 2'-hydroxyl hydrogen H2', which AMBER uses for
# a C2' hydrogen; it is found by distance instead.
_BACKBONE_DONORS = (
    ("O2'", ("HO2'", "HO'2")),
    ("O5'", ("HO5'", "H5T")),
    ("O3'", ("HO3'", "H3T")),
)


def _nucleotide_names(letter: str) -> frozenset[str]:
    """Residue names of one nucleotide across force fields.

    PDB (``A``, ``DA``), AMBER RNA and DNA with 5'/3'/both terminal forms
    (``A5``, ``A3``, ``AN``, ``DA5``), GROMACS AMBER ports (``RA``, ``RA5``),
    and CHARMM (``ADE``).
    """
    charmm = {"A": "ADE", "C": "CYT", "G": "GUA", "T": "THY", "U": "URA"}[letter]
    if letter == "T":
        stems = ("DT",)
    elif letter == "U":
        stems = ("U", "RU")
    else:
        stems = (letter, f"R{letter}", f"D{letter}")
    terminal = {stem + end for stem in stems for end in ("", "5", "3", "N")}
    return frozenset(terminal | {charmm, letter, f"D{letter}"})


# Residue name -> parent base letter, for every registered nucleotide name.
NUCLEIC_ONE_LETTER = {
    name: letter for letter in "ACGTU" for name in _nucleotide_names(letter)
}


def _nucleotide(base_donors, base_acceptors, ring, hydrophobic=()) -> ResidueChemistry:
    donors = tuple(base_donors) + _BACKBONE_DONORS
    return ResidueChemistry(
        kind=MoleculeKind.NUCLEIC_ACID,
        donors=frozenset(name for name, _hydrogens in donors),
        acceptors=frozenset(base_acceptors) | _BACKBONE_ACCEPTORS,
        negative_atoms=_PHOSPHATE_OXYGENS,
        aromatic_rings=(ring,),
        hydrophobic_atoms=frozenset(hydrophobic),
        backbone_atoms=NUCLEIC_BACKBONE_ATOMS,
        sugar_atoms=NUCLEIC_SUGAR_ATOMS,
        donor_hydrogens=donors,
    )


_PURINE = ("N9", "C8", "N7", "C5", "C6", "N1", "C2", "N3", "C4")
_PYRIMIDINE = ("N1", "C2", "N3", "C4", "C5", "C6")


def _build_default_registry() -> ChemistryRegistry:
    registry = ChemistryRegistry()
    registry.register(
        PROTEIN_RESIDUE_NAMES,
        ResidueChemistry(kind=MoleculeKind.PROTEIN, backbone_atoms=PROTEIN_BACKBONE_ATOMS),
    )
    registry.register(
        _nucleotide_names("A"),
        _nucleotide((("N6", ("H61", "H62")),), {"N1", "N3", "N7"}, _PURINE),
    )
    registry.register(
        _nucleotide_names("G"),
        _nucleotide(
            (("N1", ("H1",)), ("N2", ("H21", "H22"))), {"O6", "N3", "N7"}, _PURINE
        ),
    )
    registry.register(
        _nucleotide_names("C"),
        _nucleotide((("N4", ("H41", "H42")),), {"O2", "N3"}, _PYRIMIDINE),
    )
    # Thymine's methyl carbon is C7 (AMBER) or C5M (CHARMM); uracil has none.
    registry.register(
        _nucleotide_names("T") | _nucleotide_names("U"),
        _nucleotide((("N3", ("H3",)),), {"O2", "O4"}, _PYRIMIDINE, hydrophobic=("C7", "C5M")),
    )
    registry.register(
        {"HOH", "WAT", "H2O", "SOL", "TIP3", "TIP4", "TIP5", "SPC", "OW"},
        ResidueChemistry(
            kind=MoleculeKind.WATER,
            donors=frozenset(WATER_OXYGEN_NAMES),
            acceptors=frozenset(WATER_OXYGEN_NAMES),
        ),
    )
    return registry


# Custom residues from custom_residues.py, checked and applied in order. They
# may not take a nucleotide or water name.
CUSTOM_RESIDUES = check_custom_residues(
    _LISTED_CUSTOM_RESIDUES,
    builtin_protein=PROTEIN_RESIDUE_NAMES,
    reserved={
        name
        for name, chemistry in _build_default_registry().entries.items()
        if chemistry.kind != MoleculeKind.PROTEIN
    },
)
PROTEIN_RESIDUE_NAMES = PROTEIN_RESIDUE_NAMES | {residue.name for residue in CUSTOM_RESIDUES}
_custom_roles = resolve_role_sets(
    CUSTOM_RESIDUES,
    {
        "salt_positive": SALT_POSITIVE_RESIDUES,
        "salt_negative": SALT_NEGATIVE_RESIDUES,
        "cationic": CATIONIC_RESIDUES,
        "aromatic": AROMATIC_RESIDUES,
        "hydrophobic": HYDROPHOBIC_RESIDUES,
        "polar": POLAR_RESIDUES,
    },
)
SALT_POSITIVE_RESIDUES = _custom_roles["salt_positive"]
SALT_NEGATIVE_RESIDUES = _custom_roles["salt_negative"]
CATIONIC_RESIDUES = _custom_roles["cationic"]
AROMATIC_RESIDUES = _custom_roles["aromatic"]
HYDROPHOBIC_RESIDUES = _custom_roles["hydrophobic"]
POLAR_RESIDUES = _custom_roles["polar"]
PROTEIN_ONE_LETTER.update({residue.name: residue.one_letter for residue in CUSTOM_RESIDUES})


def add_custom_atoms(
    table: MutableMapping,
    field: str,
    convert: Callable[[object], object],
) -> None:
    """Merge the custom residues' ``field`` atoms into one detector table, in place."""
    merge_custom_atoms(table, field, convert, CUSTOM_RESIDUES)


DEFAULT_CHEMISTRY = _build_default_registry()
