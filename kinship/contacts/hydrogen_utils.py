"""Utilities for handling hydrogen atoms in structures."""

from typing import List
from MDAnalysis import Universe
from MDAnalysis.analysis import distances
from kinship.chemistry.registry import N_TERMINAL_HYDROGENS
from kinship.chemistry.registry import add_custom_atoms
from kinship.contacts.detectors.base import residue_atoms

# The below atom mappings are used to do a preliminary guess at the hydrogen atoms.
# If the standard naming is not available, we use a distance-based search, so don't 
# worry if your atom names are not in this list. 

# Standard backbone and sidechain hydrogen patterns
BACKBONE_H_DONORS = {
    # Backbone amide hydrogen, and those of a charged N-terminus.
    "N": ["H", "HN", *sorted(N_TERMINAL_HYDROGENS)],
}

# Mapping of residue types to their expected sidechain donor hydrogens
SIDECHAIN_H_DONORS = {
    "ASN": {"ND2": ["HD21", "HD22", "1HD2", "2HD2"]},
    "ARG": {
        "NE": ["HE", "HNE"],
        "NH1": ["HH11", "HH12", "1HH1", "2HH1"],
        "NH2": ["HH21", "HH22", "1HH2", "2HH2"],
    },
    "GLN": {"NE2": ["HE21", "HE22", "1HE2", "2HE2"]},
    "SER": {"OG": ["HG", "HG1", "HOG"]},
    "THR": {"OG1": ["HG1", "1HG", "HOG1"]},
    "TYR": {"OH": ["HH", "HOH"]},
    "HIE": {"NE2": ["HE2", "HNE2"]},
    "HISB": {"NE2": ["HE2", "HNE2"]},
    "HISE": {"NE2": ["HE2", "HNE2"]},
    "HSE": {"NE2": ["HE2", "HNE2"]},
    "HID": {"ND1": ["HD1", "HND1"]},
    "HSD": {"ND1": ["HD1", "HND1"]},
    "HISA": {"ND1": ["HD1", "HND1"]},
    "HISD": {"ND1": ["HD1", "HND1"]},
    "HIP": {"NE2": ["HE2"], "ND1": ["HD1"]},
    "HSP": {"NE2": ["HE2"], "ND1": ["HD1"]},
    "HISH": {"NE2": ["HE2"], "ND1": ["HD1"]},
    "HIS": {"ND1": ["HD1"], "NE2": ["HE2"]},  # Ambiguous protonation
    "LYS": {"NZ": ["HZ1", "HZ2", "HZ3", "1HZ", "2HZ", "3HZ"]},
    "LYSH": {"NZ": ["HZ1", "HZ2", "HZ3", "1HZ", "2HZ", "3HZ"]},
    "LYN": {"NZ": ["HZ2", "HZ3"]},
    "LYSN": {"NZ": ["HZ1", "HZ2", "HZ3", "1HZ", "2HZ", "3HZ"]},
    "ARN": {
        "NE": ["HE", "HNE"],
        "NH1": ["HH11", "1HH1"],
        "NH2": ["HH21", "HH22", "1HH2", "2HH2"],
    },
    "TRP": {"NE1": ["HE1", "HNE1"]},
    "CYS": {"SG": ["HG", "HSG"]},
    "CYSH": {"SG": ["HG", "HSG"]},
    "ASH": {"OD2": ["HD2"]},
    "ASPH": {"OD2": ["HD2"]},
    "GLH": {"OE2": ["HE2"]},
    "GLUH": {"OE2": ["HE2"]},
}
add_custom_atoms(
    SIDECHAIN_H_DONORS,
    "hbond_donors",
    lambda donors: {donor: list(hydrogens) for donor, hydrogens in donors},
)


def require_hydrogens(universe: Universe, source: str = "structure") -> None:
    """Raise when ``universe`` has no hydrogen atoms.

    Hydrogen bonds use donor-hydrogen-acceptor geometry. A structure without
    hydrogens is not comparable to one that includes them.
    """
    if _has_hydrogen_atoms(universe):
        return
    raise ValueError(
        f"{source} has no hydrogen atoms. Add hydrogens to the structure before analysis."
    )


def _has_hydrogen_atoms(universe: Universe) -> bool:
    """True when any atom is a hydrogen, including names such as ``1H`` or ``H01``."""
    if len(universe.atoms) == 0:
        return False
    if len(universe.select_atoms("name H*")):
        return True
    for atom in universe.atoms:
        name = str(atom.name).strip().upper()
        element = str(getattr(atom, "element", "") or "").strip().upper()
        if element == "H" or (name[:1].isdigit() and "H" in name):
            return True
    return False


def get_hydrogens_for_donor(
    donor_atom_name: str,
    res_num: int,
    res_name: str,
    universe: Universe,
    max_bond_length: float = 1.2,
    chain: str = "",
) -> List[str]:
    """
    Get all hydrogen atoms bonded to a donor atom.
    
    For donors with multiple hydrogens (like NH3+ on LYS), returns all of them.
    
    Args:
        donor_atom_name: Name of the donor atom.
        res_num: Residue number.
        res_name: Residue name.
        universe: MDAnalysis Universe.
        max_bond_length: Maximum distance to consider as bonded.
        
    Returns:
        List of hydrogen atom names.
    """
    # First try standard names
    if donor_atom_name == "N":
        standard_candidates = BACKBONE_H_DONORS["N"]
    elif res_name in SIDECHAIN_H_DONORS and donor_atom_name in SIDECHAIN_H_DONORS[res_name]:
        standard_candidates = SIDECHAIN_H_DONORS[res_name][donor_atom_name]
    else:
        standard_candidates = []
    
    found_hydrogens = []
    
    # Try standard names first
    for h_name in standard_candidates:
        h_atoms = residue_atoms(universe, res_num, chain, f"name {h_name}")
        if len(h_atoms) > 0:
            found_hydrogens.append(h_name)
    
    if found_hydrogens:
        return found_hydrogens
    
    # Fall back to distance-based search
    donor = residue_atoms(universe, res_num, chain, f"name {donor_atom_name}")
    if len(donor) == 0:
        return []
    
    # Find all hydrogens in this residue
    h_atoms = residue_atoms(universe, res_num, chain, "name H*")
    if len(h_atoms) == 0:
        return []
    
    # Find all hydrogens within bonding distance
    dists = distances.distance_array(donor.positions, h_atoms.positions)[0]
    
    for i, dist in enumerate(dists):
        if dist < max_bond_length:
            found_hydrogens.append(h_atoms[i].name)
    
    return found_hydrogens
