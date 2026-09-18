"""Nonstandard protein residue names used by chemistry, classification, and detectors."""

from kinship.alignment.sequence_utils import THREE_TO_ONE
from kinship.chemistry.registry import (
    AROMATIC_RESIDUES,
    CATIONIC_RESIDUES,
    DEFAULT_CHEMISTRY,
    HYDROPHOBIC_RESIDUES,
    PROTEIN_RESIDUE_NAMES,
    SALT_NEGATIVE_RESIDUES,
    SALT_POSITIVE_RESIDUES,
)
from kinship.contacts.detectors.cation_pi import CAT_PI_RES_ATOMS_CATION, CAT_PI_RES_ATOMS_PI
from kinship.contacts.detectors.hbond import SC_HBOND_RES_ATOMS_ACCEPTOR, SC_HBOND_RES_ATOMS_DONOR
from kinship.contacts.detectors.pi_pi import PI_PI_RES_ATOMS
from kinship.contacts.detectors.salt_bridge import SB_RES_ATOMS_NEGATIVE, SB_RES_ATOMS_POSITIVE
from kinship.contacts.fast.classification import classify_fast_pair
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import MoleculeKind


def test_nonstandard_names_are_protein():
    for name in (
        "CSP", "SEP", "TPO", "PTR", "HIP", "HIE", "HID", "HSD", "HSE", "HSP",
        "LYN", "ARN", "CYM", "ASH", "GLH", "AS4", "GL4", "CYX",
    ):
        assert name in PROTEIN_RESIDUE_NAMES
        assert MoleculeKind.from_name(name) == MoleculeKind.PROTEIN
        assert DEFAULT_CHEMISTRY.kind_for(name) == MoleculeKind.PROTEIN


def test_salt_and_hydrophobic_roles():
    assert {"LYS", "ARG", "HIP", "HSP"} <= SALT_POSITIVE_RESIDUES
    assert "LYN" not in SALT_POSITIVE_RESIDUES
    assert "ARN" not in SALT_POSITIVE_RESIDUES
    assert {"ASP", "GLU", "CYM", "SEP", "TPO", "PTR", "CSP", "AS4", "GL4"} <= SALT_NEGATIVE_RESIDUES
    assert "CYM" not in HYDROPHOBIC_RESIDUES
    assert "HSE" in AROMATIC_RESIDUES
    assert "PTR" in AROMATIC_RESIDUES
    assert "HIP" in CATIONIC_RESIDUES


def test_fast_classify_nonstandard_pairs():
    empty = set()
    assert classify_fast_pair(1, 10, "HIP", "ASP", empty) == InteractionType.SALT_BRIDGE
    assert classify_fast_pair(1, 10, "LYS", "SEP", empty) == InteractionType.SALT_BRIDGE
    assert classify_fast_pair(1, 10, "ARG", "CSP", empty) == InteractionType.SALT_BRIDGE
    assert classify_fast_pair(1, 10, "LYN", "ASP", empty) != InteractionType.SALT_BRIDGE
    assert classify_fast_pair(1, 10, "ALA", "CYX", empty) == InteractionType.HYDROPHOBIC
    assert classify_fast_pair(1, 10, "ALA", "CYM", empty) == InteractionType.VDW


def test_detector_atom_tables_cover_aliases():
    assert SB_RES_ATOMS_POSITIVE["HIP"]
    assert SB_RES_ATOMS_NEGATIVE["CSP"]
    assert PI_PI_RES_ATOMS["HSE"] == PI_PI_RES_ATOMS["HIE"]
    assert PI_PI_RES_ATOMS["PTR"] == PI_PI_RES_ATOMS["TYR"]
    assert CAT_PI_RES_ATOMS_CATION["HSP"]
    assert CAT_PI_RES_ATOMS_PI["HSD"]
    assert "HSD" in SC_HBOND_RES_ATOMS_DONOR
    assert "AS4" in SC_HBOND_RES_ATOMS_ACCEPTOR
    assert "GLH" in SC_HBOND_RES_ATOMS_DONOR


def test_sequence_letters_for_modified_residues():
    assert THREE_TO_ONE["CSP"] == "C"
    assert THREE_TO_ONE["SEP"] == "S"
    assert THREE_TO_ONE["GLH"] == "E"
    assert THREE_TO_ONE["LYN"] == "K"
    assert THREE_TO_ONE["HSP"] == "H"
