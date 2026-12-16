"""Atom roles of named ligands, read from their bond graph and hydrogens.

Each ligand residue becomes a :class:`ResidueChemistry` with kind LIGAND,
keyed by atom name, so the detectors can treat it like a registered residue.
Bonds come from the topology when it has them and are otherwise guessed from
covalent radii. Hydrogens are explicit, so protonation states are read
directly:

* donor: N, O, or S with a bonded hydrogen
* acceptor: any O; N with no hydrogen and fewer than three neighbors
* positive: N with four neighbors; the N atoms of an amidinium, guanidinium,
  or imidazolium group (a carbon with three neighbors, no O or S, and at
  least two N neighbors that each have three neighbors)
* negative: terminal O without hydrogen on a carboxylate or phosphate (at
  least two) or a sulfonate or sulfate (at least three)
* aromatic ring: a planar 5- or 6-membered ring of sp2 atoms
* hydrophobic: C bonded only to C and H, and Cl, Br, and I
* halogen-bond donor: Cl, Br, or I bonded to one carbon (F is not one)
* metal: an atom of a metal element, such as a named Mg2+ or Zn2+ ion

Pyridinium-type cations are not identified.
"""

from __future__ import annotations

import warnings
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from kinship.chemistry.registry import ResidueChemistry
from kinship.core.endpoints import MoleculeKind

# Covalent radii in Å (Cordero et al. 2008). A pair is bonded within their sum plus tolerance.
_COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "SI": 1.11,
    "P": 1.07, "S": 1.05, "CL": 1.02, "SE": 1.20, "BR": 1.20, "I": 1.39,
}
_BOND_TOLERANCE = 0.4
_PLANAR_TOLERANCE = 0.25
_HALOGENS = frozenset({"CL", "BR", "I"})
# Metal cations, after PLIP's list (Salentin et al. 2015).
_METALS = frozenset({
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN", "FE", "CO", "NI",
    "CU", "ZN", "CD", "HG", "PT", "AU", "AG", "PB", "AL", "GA", "IN", "TL", "SB",
    "MO", "W", "V", "CR", "RU", "RH", "PD", "OS", "IR",
    "LA", "CE", "PR", "SM", "EU", "GD", "TB", "YB", "LU",
})
# First letters of organic atom names, where a metal symbol is ambiguous (CA, NA, HG, PB).
_ORGANIC_INITIALS = frozenset("HCNOSPBI")
# CHARMM ion names that do not start with their element symbol.
_ION_NAMES = {
    "LIT": "LI", "SOD": "NA", "POT": "K", "RUB": "RB", "CES": "CS", "CAL": "CA",
    "BAR": "BA", "CAD": "CD", "CLA": "CL",
}
# Nearest-atom distance in Å beyond which an unnamed-element atom is not covalently bonded.
_UNBONDED = 1.75
_CACHE = "_kinship_ligand_chemistry"

ChemistryMap = Dict[Tuple[int, str], ResidueChemistry]


def _topology_element(atom) -> str:
    return str(getattr(atom, "element", "") or "").strip().upper()


def atom_element(atom) -> str:
    """Upper-case element symbol, from the topology or else the atom name.

    Without a topology element, a single-atom residue is an ion: its name
    without charge or digits (MG2+, ZN2, Na+), or a CHARMM ion name (SOD,
    CAL). In a larger residue, a name starting with a metal symbol is that
    metal only when no organic element shares its first letter (FE, ZN, MG,
    MN, but not CO, CA, or NA); otherwise the first letter is the element.
    """
    element = _topology_element(atom)
    if element:
        return element
    name = atom.name.strip().upper().lstrip("0123456789")
    if len(atom.residue.atoms) == 1:
        ion = name.rstrip("0123456789+-")
        ion = _ION_NAMES.get(ion, ion)
        if ion in _METALS or ion in _HALOGENS or ion == "F":
            return ion
    if name[:2] in {"CL", "BR"}:
        return name[:2]
    if name[:2] in _METALS and name[0] not in _ORGANIC_INITIALS:
        return name[:2]
    return name[:1]


def _bond_graph(residue):
    """Atom index -> bonded atom indices within one residue."""
    atoms = residue.atoms
    index_of = {int(atom.index): position for position, atom in enumerate(atoms)}
    neighbors = {position: set() for position in range(len(atoms))}
    bonds = getattr(atoms, "bonds", None) if hasattr(atoms.universe, "bonds") else None
    if bonds is not None and len(bonds):
        for bond in bonds:
            first, second = (int(atom.index) for atom in bond.atoms)
            if first in index_of and second in index_of:
                neighbors[index_of[first]].add(index_of[second])
                neighbors[index_of[second]].add(index_of[first])
        return neighbors
    elements = [atom_element(atom) for atom in atoms]
    radii = np.array([_COVALENT_RADII.get(element, 0.77) for element in elements])
    positions = atoms.positions
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    limit = radii[:, None] + radii[None, :] + _BOND_TOLERANCE
    for first, second in zip(*np.nonzero((distances <= limit) & (distances > 0.4))):
        if first < second and not (elements[first] == "H" and elements[second] == "H"):
            neighbors[int(first)].add(int(second))
            neighbors[int(second)].add(int(first))
    return neighbors


def _rings(neighbors, elements, positions):
    """Planar 5- and 6-membered rings of sp2 atoms."""
    import networkx as nx

    heavy = nx.Graph()
    for atom, bonded in neighbors.items():
        if elements[atom] == "H":
            continue
        heavy.add_node(atom)
        heavy.add_edges_from((atom, other) for other in bonded if elements[other] != "H")
    rings = []
    for cycle in nx.minimum_cycle_basis(heavy):
        if len(cycle) not in (5, 6):
            continue
        ordered = [edge[0] for edge in nx.find_cycle(heavy.subgraph(cycle))]
        if not all(_is_sp2(atom, neighbors, elements) for atom in ordered):
            continue
        coordinates = positions[ordered] - positions[ordered].mean(axis=0)
        normal = np.linalg.svd(coordinates)[2][-1]
        if np.max(np.abs(coordinates @ normal)) <= _PLANAR_TOLERANCE:
            rings.append(ordered)
    return rings


def _is_sp2(atom, neighbors, elements) -> bool:
    connections = len(neighbors[atom])
    element = elements[atom]
    if element == "C":
        return connections == 3
    if element == "N":
        return connections in (2, 3)
    if element in {"O", "S"}:
        return connections == 2
    return False


def _cationic_nitrogens(neighbors, elements):
    """N atoms of amidinium, guanidinium, and imidazolium groups."""
    found = set()
    for atom, bonded in neighbors.items():
        if elements[atom] != "C" or len(bonded) != 3:
            continue
        if any(elements[other] in {"O", "S"} for other in bonded):
            continue
        nitrogens = [other for other in bonded if elements[other] == "N"]
        if len(nitrogens) >= 2 and all(len(neighbors[n]) == 3 for n in nitrogens):
            found.update(nitrogens)
    return found


def _anionic_oxygens(neighbors, elements, hydrogen_count):
    """Terminal O without hydrogen on carboxylate, phosphate, sulfonate, or sulfate."""
    found = set()
    for atom, bonded in neighbors.items():
        minimum = {"C": 2, "P": 2, "S": 3}.get(elements[atom])
        if minimum is None:
            continue
        terminal = [
            other
            for other in bonded
            if elements[other] == "O" and len(neighbors[other]) == 1 and hydrogen_count[other] == 0
        ]
        if len(terminal) >= minimum:
            found.update(terminal)
    return found


def perceive_ligand(residue) -> ResidueChemistry:
    """Atom roles of one ligand residue."""
    from kinship.contacts.selections import residue_label

    atoms = residue.atoms
    names = [atom.name.strip() for atom in atoms]
    label = residue_label(residue)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"Ligand {label} has duplicate atom names ({', '.join(duplicates)}). "
            "Atom roles are kept by name, so each atom in a ligand needs a unique name."
        )
    elements = [atom_element(atom) for atom in atoms]
    _warn_about_ambiguous_metals(atoms, label, names, elements)
    metals = sorted(names[atom] for atom in range(len(atoms)) if elements[atom] in _METALS)
    if "H" not in elements and len(metals) < len(atoms):
        warnings.warn(
            f"Ligand {label} has no hydrogen atoms, so its donors and charged groups "
            "cannot be identified.",
            UserWarning,
            stacklevel=3,
        )
    neighbors = _bond_graph(residue)
    hydrogens = {
        atom: [other for other in bonded if elements[other] == "H"]
        for atom, bonded in neighbors.items()
    }
    hydrogen_count = {atom: len(found) for atom, found in hydrogens.items()}

    donor_hydrogens = tuple(
        (names[atom], tuple(names[h] for h in sorted(hydrogens[atom])))
        for atom in range(len(atoms))
        if elements[atom] in {"N", "O", "S"} and hydrogens[atom]
    )
    acceptors = {
        names[atom]
        for atom in range(len(atoms))
        if elements[atom] == "O"
        or (elements[atom] == "N" and hydrogen_count[atom] == 0 and len(neighbors[atom]) < 3)
    }
    positive = {
        names[atom]
        for atom in range(len(atoms))
        if elements[atom] == "N" and len(neighbors[atom]) == 4
    } | {names[atom] for atom in _cationic_nitrogens(neighbors, elements)}
    negative = {names[atom] for atom in _anionic_oxygens(neighbors, elements, hydrogen_count)}
    rings = tuple(
        tuple(names[atom] for atom in ring)
        for ring in _rings(neighbors, elements, atoms.positions)
    )
    hydrophobic = {
        names[atom]
        for atom in range(len(atoms))
        if (
            elements[atom] == "C"
            and all(elements[other] in {"C", "H"} for other in neighbors[atom])
        )
        or elements[atom] in _HALOGENS
    }
    halogen_donors = tuple(
        (names[atom], names[carbon])
        for atom in range(len(atoms))
        if elements[atom] in _HALOGENS
        for carbon in neighbors[atom]
        if elements[carbon] == "C" and len(neighbors[atom]) == 1
    )
    chemistry = ResidueChemistry(
        kind=MoleculeKind.LIGAND,
        donors=frozenset(name for name, _ in donor_hydrogens),
        acceptors=frozenset(acceptors),
        positive_atoms=frozenset(positive),
        negative_atoms=frozenset(negative),
        aromatic_rings=rings,
        hydrophobic_atoms=frozenset(hydrophobic),
        donor_hydrogens=donor_hydrogens,
        halogen_donors=halogen_donors,
        metal_atoms=frozenset(metals),
    )
    if not metals:
        # Atom roles carry no metal charge, so a metal always disagrees.
        _warn_if_charges_disagree(residue, label, chemistry, neighbors, elements, names)
    return chemistry


def _warn_about_ambiguous_metals(atoms, label, names, elements) -> None:
    """Warn about an atom named like a metal (CO, CA, NI) that is read as an organic element.

    Only atoms without a topology element and with no other atom of the
    residue within covalent reach are reported, so a bonded carbon named CA
    or a heme nitrogen named NA stays quiet.
    """
    if len(atoms) < 2:
        return
    positions = atoms.positions
    for index, atom in enumerate(atoms):
        name = names[index].upper().lstrip("0123456789")
        if _topology_element(atom) or elements[index] in _METALS or name[:2] not in _METALS:
            continue
        others = np.delete(positions, index, axis=0)
        if np.linalg.norm(others - positions[index], axis=1).min() < _UNBONDED:
            continue
        warnings.warn(
            f"Ligand {label} atom {names[index]} has no element in the topology, so it is "
            f"read as {elements[index]}. If it is {name[:2].capitalize()}, use a topology "
            "with elements (a PDB with an element column, prmtop, or tpr) so its metal "
            "coordination is detected.",
            UserWarning,
            stacklevel=4,
        )


def _formal_charge(chemistry, neighbors, elements, names) -> int:
    """Net charge implied by the charged groups: one per cation, one per anionic center."""
    index_of = {name: index for index, name in enumerate(names)}
    negative = {index_of[name] for name in chemistry.negative_atoms}
    centers = {}
    for oxygen in negative:
        (center,) = neighbors[oxygen]
        centers[center] = centers.get(center, 0) + 1
    # A center with k terminal anionic oxygens carries k - 1 (C, P) or k - 2 (S) charges.
    anionic = sum(count - (2 if elements[center] == "S" else 1) for center, count in centers.items())
    ammonium = sum(
        1 for name in chemistry.positive_atoms
        if elements[index_of[name]] == "N" and len(neighbors[index_of[name]]) == 4
    )
    cationic_carbons = {
        center
        for name in chemistry.positive_atoms
        if len(neighbors[index_of[name]]) == 3
        for center in neighbors[index_of[name]]
        if elements[center] == "C"
        and len(neighbors[center]) == 3
        and sum(names[other] in chemistry.positive_atoms for other in neighbors[center]) >= 2
    }
    return ammonium + len(cationic_carbons) - anionic


def _warn_if_charges_disagree(residue, label, chemistry, neighbors, elements, names) -> None:
    charges = getattr(residue.atoms, "charges", None)
    if charges is None or not np.any(np.abs(charges) > 1e-6):
        return
    topology = int(round(float(np.sum(charges))))
    formal = _formal_charge(chemistry, neighbors, elements, names)
    if topology != formal:
        warnings.warn(
            f"Ligand {label}: its atom roles imply a net charge of {formal:+d}, but the "
            f"topology charges sum to {topology:+d}. Salt bridges use the atom roles.",
            UserWarning,
            stacklevel=3,
        )


def perceive_ligands(residues) -> ChemistryMap:
    """Atom roles of each named ligand residue, keyed by (resid, chain ID) and (resid, segid)."""
    table: ChemistryMap = {}
    for residue in residues:
        chemistry = perceive_ligand(residue)
        atom = residue.atoms[0]
        for chain in {str(getattr(atom, "chainID", "") or ""), str(getattr(atom, "segid", "") or "")}:
            table[(int(residue.resid), chain)] = chemistry
    return table


def install_ligand_chemistry(universe, chemistry: Optional[Mapping]) -> None:
    """Make ligand atom roles available to the detectors on ``universe``."""
    universe.__dict__[_CACHE] = dict(chemistry or {})


def ligand_chemistry(universe, res_num, chain: str = "") -> Optional[ResidueChemistry]:
    """Atom roles of a named ligand residue, or None when it is not one.

    Without a chain (fast analysis, where ligand numbers are unique), the
    residue number alone selects the ligand.
    """
    table = universe.__dict__.get(_CACHE)
    if not table:
        return None
    number = int(res_num)
    if chain:
        return table.get((number, chain))
    matches = {id(value): value for (resid, _), value in table.items() if resid == number}
    return next(iter(matches.values())) if len(matches) == 1 else None
