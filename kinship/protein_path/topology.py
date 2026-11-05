"""Protein residue nodes and covalent/peptide neighbors from a topology."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from MDAnalysis import Universe

from kinship.chemistry.registry import PROTEIN_RESIDUE_NAMES
from kinship.core.endpoints import DEFAULT_WATER_NAMES, Endpoint, MoleculeKind
from kinship.preparation.prep_topology import chain_id_of_atom, is_missing_chain_id
from kinship.protein_path.constants import (
    CYS_NAMES,
    DISULFIDE_SG_CUTOFF,
    PEPTIDE_CN_CUTOFF,
)


def residue_chain(residue) -> str:
    """PDB chainID only (never segid). Empty until chains are assigned."""
    return chain_id_of_atom(residue.atoms[0])


def residue_node_id(residue) -> str:
    """``NAME-NUM-CHAIN`` token matching :meth:`Endpoint.node_id`."""
    return Endpoint.from_residue(
        residue.resname,
        int(residue.resid),
        chain=residue_chain(residue),
    ).node_id()


def usable_contact_chain(chain: str) -> str:
    value = str(chain or "").strip()
    return "" if is_missing_chain_id(value) else value


def endpoint_graph_id(
    endpoint: Endpoint,
    protein_nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Optional[str]:
    """Node token for a contact endpoint using assigned PDB chainIDs only.

    Blank/SYSTEM contact chains are mapped only when that residue number is
    unique in the topology (monomer). Homodimer copies are not collapsed to A.
    """
    chain = usable_contact_chain(endpoint.chain)
    if chain:
        return Endpoint.from_residue(
            endpoint.name,
            endpoint.number,
            chain=chain,
            part=endpoint.part,
            kind=endpoint.kind,
        ).node_id()
    matches = [
        node_id
        for node_id, attrs in (protein_nodes or {}).items()
        if attrs.get("number") == int(endpoint.number)
        and str(attrs.get("name")) == str(endpoint.name)
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        return Endpoint.from_residue(
            endpoint.name,
            endpoint.number,
            chain="A",
            part=endpoint.part,
            kind=endpoint.kind,
        ).node_id()
    return None


def protein_residues(universe: Universe):
    """Protein residues in ``universe`` (amino-acid fallback if needed)."""
    protein = universe.select_atoms("protein")
    if len(protein) == 0:
        names = " ".join(sorted(PROTEIN_RESIDUE_NAMES))
        protein = universe.select_atoms(f"resname {names}")
    return protein.residues


def _atom_named(residue, name: str):
    atoms = residue.atoms.select_atoms(f"name {name}")
    if len(atoms) == 0:
        return None
    return atoms[0]


def _distance(atom_a, atom_b) -> float:
    return float(np.linalg.norm(atom_a.position - atom_b.position))


def _bonded_in_topology(atom_a, atom_b, universe: Universe) -> bool:
    bonds = getattr(universe, "bonds", None)
    if bonds is None or len(bonds) == 0:
        return False
    index_a = int(atom_a.index)
    index_b = int(atom_b.index)
    for bond in bonds:
        indices = {int(atom.index) for atom in bond.atoms}
        if index_a in indices and index_b in indices:
            return True
    return False


def _atoms_linked(atom_a, atom_b, universe: Universe, cutoff: float) -> bool:
    if atom_a is None or atom_b is None:
        return False
    return _bonded_in_topology(atom_a, atom_b, universe) or _distance(atom_a, atom_b) <= cutoff


def peptide_bonded(res_i, res_j, universe: Universe, cutoff: float = PEPTIDE_CN_CUTOFF) -> bool:
    """True if ``res_i`` C is bonded (or C–N distance ≤ cutoff) to ``res_j`` N."""
    return _atoms_linked(_atom_named(res_i, "C"), _atom_named(res_j, "N"), universe, cutoff)


def disulfide_bonded(res_i, res_j, universe: Universe, cutoff: float = DISULFIDE_SG_CUTOFF) -> bool:
    if res_i.resname.upper() not in CYS_NAMES or res_j.resname.upper() not in CYS_NAMES:
        return False
    return _atoms_linked(_atom_named(res_i, "SG"), _atom_named(res_j, "SG"), universe, cutoff)


def protein_nodes_from_universe(universe: Universe) -> Dict[str, Dict[str, Any]]:
    """Map node ids to residue attributes for every protein residue."""
    nodes: Dict[str, Dict[str, Any]] = {}
    for residue in protein_residues(universe):
        chain = residue_chain(residue)
        node_id = residue_node_id(residue)
        nodes[node_id] = {
            "name": str(residue.resname),
            "number": int(residue.resid),
            "chain": chain,
            "kind": MoleculeKind.PROTEIN.value,
        }
    return nodes


def named_ligand_residues(universe: Universe, ligands):
    """Residues named by ``ligands`` (as for :meth:`ContactAnalyzer.analyze`), or none."""
    from kinship.contacts.selections import LigandSpec, ligand_residues

    return ligand_residues(universe, LigandSpec.parse(ligands), DEFAULT_WATER_NAMES)


def ligand_nodes_from_universe(universe: Universe, ligands) -> Dict[str, Dict[str, Any]]:
    """Map node ids to residue attributes for every named ligand residue."""
    return {
        residue_node_id(residue): {
            "name": str(residue.resname),
            "number": int(residue.resid),
            "chain": residue_chain(residue),
            "kind": MoleculeKind.LIGAND.value,
        }
        for residue in named_ligand_residues(universe, ligands)
    }


def covalent_neighbors_from_universe(
    universe: Universe,
    *,
    peptide_cutoff: float = PEPTIDE_CN_CUTOFF,
    include_disulfides: bool = False,
    disulfide_cutoff: float = DISULFIDE_SG_CUTOFF,
) -> List[Tuple[str, str, str]]:
    """Peptide (and optional disulfide) residue pairs with a real covalent link.

    Consecutive residues on a chain are connected only when C–N is bonded or
    within ``peptide_cutoff``; chain breaks are skipped.
    """
    residues = list(protein_residues(universe))
    by_chain: Dict[str, list] = defaultdict(list)
    for residue in residues:
        by_chain[residue_chain(residue)].append(residue)

    edges: List[Tuple[str, str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for chain_residues in by_chain.values():
        chain_residues.sort(key=lambda residue: (int(residue.resid), int(residue.resindex)))
        for first, second in zip(chain_residues, chain_residues[1:]):
            if peptide_bonded(first, second, universe, cutoff=peptide_cutoff):
                _add_covalent_pair(first, second, "peptide", edges, seen)
    if include_disulfides:
        for i, first in enumerate(residues):
            for second in residues[i + 1 :]:
                if disulfide_bonded(first, second, universe, cutoff=disulfide_cutoff):
                    _add_covalent_pair(first, second, "disulfide", edges, seen)
    return edges


def _add_covalent_pair(first, second, covalent_type: str, edges, seen) -> None:
    left, right = residue_node_id(first), residue_node_id(second)
    key = tuple(sorted((left, right)))
    if left == right or key in seen:
        return
    seen.add(key)
    edges.append((key[0], key[1], covalent_type))
