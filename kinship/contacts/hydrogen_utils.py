"""Utilities for handling hydrogen atoms in structures."""

from typing import Dict, List, Tuple, Optional
import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis import distances
from kinship.chemistry.registry import add_custom_atoms
from kinship.contacts.detectors.base import residue_atoms

# The below atom mappings are used to do a preliminary guess at the hydrogen atoms.
# If the standard naming is not available, we use a distance-based search, so don't 
# worry if your atom names are not in this list. 

# Standard backbone and sidechain hydrogen patterns
BACKBONE_H_DONORS = {
    # Backbone amide hydrogen
    "N": ["H", "HN", "H1", "HN1"],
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


def has_standard_hydrogen_names(universe: Universe) -> bool:
    """
    Check if the structure has standard hydrogen naming.
    
    Args:
        universe: MDAnalysis Universe object.
        
    Returns:
        True if standard naming is detected, False otherwise.
    """
    # Check for common standard hydrogen names
    standard_names = ["H", "HA", "HB", "HG", "HD", "HE", "HZ", "HH"]
    
    for name in standard_names:
        atoms = universe.select_atoms(f"name {name}*")
        if len(atoms) > 0:
            return True
    
    # Check for numbered non-standard names like H01, H02
    h_atoms = universe.select_atoms("name H*")
    if len(h_atoms) > 0:
        # Check if names match pattern H[0-9]+
        for atom in h_atoms[:10]:  # Check first 10
            name = atom.name
            if len(name) >= 2 and name[0] == 'H' and name[1:].isdigit():
                return False  # Non-standard naming detected
    
    return True


def guess_hydrogen_for_donor(
    donor_atom_name: str,
    res_num: int,
    res_name: str,
    universe: Universe,
) -> Optional[str]:
    """
    Guess which hydrogen atom is bonded to a donor atom.
    
    Uses distance-based heuristics when standard naming isn't available.
    
    Args:
        donor_atom_name: Name of the donor atom (e.g., 'N', 'ND2').
        res_num: Residue number.
        res_name: Residue name.
        universe: MDAnalysis Universe.
        
    Returns:
        Name of the hydrogen atom, or None if not found.
    """
    # First try standard names
    if donor_atom_name == "N":
        candidates = BACKBONE_H_DONORS["N"]
    elif res_name in SIDECHAIN_H_DONORS and donor_atom_name in SIDECHAIN_H_DONORS[res_name]:
        candidates = SIDECHAIN_H_DONORS[res_name][donor_atom_name]
    else:
        candidates = []
    
    # Try standard names first
    for h_name in candidates:
        h_atoms = universe.select_atoms(f"name {h_name} and resid {res_num}")
        if len(h_atoms) > 0:
            return h_name
    
    # Fall back to distance-based search
    donor = universe.select_atoms(f"name {donor_atom_name} and resid {res_num}")
    if len(donor) == 0:
        return None
    
    # Find all hydrogens in this residue
    h_atoms = universe.select_atoms(f"name H* and resid {res_num}")
    if len(h_atoms) == 0:
        return None
    
    # Find closest hydrogen to donor (should be ~1.0 Å for N-H bond)
    dists = distances.distance_array(donor.positions, h_atoms.positions)[0]
    
    # N-H bond length is typically ~1.01 Å, allow up to 1.2 Å
    closest_idx = np.argmin(dists)
    if dists[closest_idx] < 1.2:
        return h_atoms[closest_idx].name
    
    return None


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


def create_hydrogen_mapping(
    universe: Universe,
    verbose: bool = False,
) -> Dict[Tuple[int, str], List[str]]:
    """
    Create a mapping of donor atoms to their hydrogen atoms.
    
    This is useful for structures with non-standard hydrogen naming.
    
    Args:
        universe: MDAnalysis Universe.
        verbose: Whether to print mapping information.
        
    Returns:
        Dictionary mapping (resid, donor_name) to list of hydrogen names.
    """
    mapping = {}
    
    # All potential donor atoms
    donor_atoms = ["N"]  # Backbone
    for res_donors in SIDECHAIN_H_DONORS.values():
        donor_atoms.extend(res_donors.keys())
    donor_atoms = list(set(donor_atoms))
    
    for residue in universe.residues:
        res_num = residue.resid
        res_name = residue.resname
        
        for donor_name in donor_atoms:
            hydrogens = get_hydrogens_for_donor(
                donor_name, res_num, res_name, universe
            )
            if hydrogens:
                mapping[(res_num, donor_name)] = hydrogens
                if verbose:
                    print(f"  {res_name}{res_num} {donor_name}: {hydrogens}")
    
    return mapping
