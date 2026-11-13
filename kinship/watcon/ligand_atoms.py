"""Ligand atoms behind each ligand–water contact of a trajectory, for PyMOL dashes."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from kinship.alignment.superposition import fit
from kinship.contacts.selections import protein_selection
from kinship.core.constants import DEFAULT_WATER_NAMES
from kinship.core.endpoints import MoleculeKind
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.core.progress import progress
from kinship.water.coordinates import assign_waters_to_sites


def _ligand_water_pair(interaction):
    """Return (ligand endpoint, water endpoint) when one end is an unpinned ligand."""
    ends = (interaction.endpoint1, interaction.endpoint2)
    for index, endpoint in enumerate(ends):
        partner = ends[1 - index]
        if (
            not endpoint.atom
            and endpoint.kind in {MoleculeKind.LIGAND, MoleculeKind.OTHER}
            and partner.is_water
            and partner.coordinate is not None
        ):
            return endpoint, partner
    return None


def _atom_element(atom) -> str:
    element = str(getattr(atom, "element", "") or "").upper()
    if element:
        return element
    name = atom.name.strip().upper()
    return "H" if name.startswith("H") else name[:1]


def _is_hydrogen(atom) -> bool:
    return _atom_element(atom) == "H"


def _is_hbond_heavy(atom) -> bool:
    """Donor or acceptor heavy atom. Carbon is not one."""
    return _atom_element(atom) in {"N", "O", "F", "S"}


def _residue_group(universe, endpoint):
    """All atoms of one residue, hydrogens included. Names match in either case."""
    name = str(endpoint.name)
    names = " ".join(dict.fromkeys((name, name.upper(), name.lower())))
    selection = universe.select_atoms(f"resname {names} and resid {endpoint.number}")
    if len(selection) == 0:
        selection = universe.select_atoms(f"resid {endpoint.number} and not {protein_selection()}")
    return selection


def _heavy_atom_group(universe, endpoint):
    """Heavy atoms of one residue. Residue names are matched in either case."""
    selection = _residue_group(universe, endpoint)
    kept = [atom.index for atom in selection if not _is_hydrogen(atom)]
    if not kept:
        return universe.atoms[[]]
    return universe.atoms[kept]


def _hbond_angle(donor, hydrogen, acceptor) -> float:
    first = np.asarray(donor, dtype=float) - np.asarray(hydrogen, dtype=float)
    second = np.asarray(acceptor, dtype=float) - np.asarray(hydrogen, dtype=float)
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom == 0.0:
        return 0.0
    cosine = float(np.clip(np.dot(first, second) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _hbond_ligand_names(ligand_atoms, water_atoms) -> set:
    """Ligand donor or acceptor atoms that hydrogen-bond these waters.

    Same geometry as the trajectory H-bond search: donor–acceptor within 3 Å
    and a donor–hydrogen–acceptor angle of at least 150 degrees. The recorded
    atom is that donor or acceptor, which is nitrogen, oxygen, fluorine, or sulfur.
    """
    ligand_h = [atom for atom in ligand_atoms if _is_hydrogen(atom)]
    ligand_heavy = [atom for atom in ligand_atoms if _is_hbond_heavy(atom)]
    water_h = [atom for atom in water_atoms if _is_hydrogen(atom)]
    water_heavy = [atom for atom in water_atoms if _is_hbond_heavy(atom)]
    names = set()

    def acceptors_hit_by(donors, hydrogens, acceptors, record_donor: bool) -> None:
        for hydrogen in hydrogens:
            hydrogen_position = hydrogen.position
            donor = None
            best = 1.2
            for atom in donors:
                distance = float(np.linalg.norm(atom.position - hydrogen_position))
                if 0.01 < distance <= best:
                    best = distance
                    donor = atom
            if donor is None:
                continue
            for acceptor in acceptors:
                span = float(np.linalg.norm(donor.position - acceptor.position))
                if span > 3.0 or span < 0.01:
                    continue
                if _hbond_angle(donor.position, hydrogen_position, acceptor.position) < 150.0:
                    continue
                recorded = donor if record_donor else acceptor
                names.add(recorded.name.strip())

    acceptors_hit_by(water_heavy, water_h, ligand_heavy, record_donor=False)
    acceptors_hit_by(ligand_heavy, ligand_h, water_heavy, record_donor=True)
    return names


def _align_to_first_frame(universe) -> None:
    """Put the current frame into the frame-0 protein frame, matching density sites."""
    mobile = universe.select_atoms(f"{protein_selection()} and name CA")
    if len(mobile) < 3 or not hasattr(universe, "_kinship_align_reference"):
        return
    reference = universe._kinship_align_reference
    if len(reference) != len(mobile):
        return
    rotation, translation = fit(reference, mobile.positions)
    universe.atoms.positions = universe.atoms.positions @ rotation + translation


def assign_ligand_trajectory_atoms(
    interactions: List[Interaction],
    universe,
    *,
    water_selection: Optional[str] = None,
    stride: int = 1,
    contact_cutoff: float = 6.0,
    site_cutoff: float = 1.5,
) -> List[Interaction]:
    """Draw each water–ligand contact to the ligand atoms that form it.

    A van der Waals contact uses the ligand heavy atom closest to the waters
    in that site on each frame. A hydrogen bond uses the ligand donor or
    acceptor from that hydrogen bond, so the dash is not moved onto a carbon.
    """

    wanted = []
    for index, interaction in enumerate(interactions):
        pair = _ligand_water_pair(interaction)
        if pair is not None:
            wanted.append((index, pair[0], pair[1], interaction.interaction_type))
    if not wanted:
        return list(interactions)

    ligand_groups = {}
    ligand_residues = {}
    for _index, ligand, _water, _kind in wanted:
        key = (str(ligand.name).upper(), ligand.number)
        ligand_groups.setdefault(key, _heavy_atom_group(universe, ligand))
        ligand_residues.setdefault(key, _residue_group(universe, ligand))
    sites = {}
    for _index, _ligand, water, _kind in wanted:
        sites[int(water.number)] = np.asarray(water.coordinate, dtype=float)
    if water_selection is None:
        names = " ".join(sorted(DEFAULT_WATER_NAMES))
        water_selection = f"resname {names} and not name H*"

    frame_indices = list(range(0, len(universe.trajectory), max(1, int(stride))))
    if len(frame_indices) > 1:
        universe.trajectory[0]
        reference = universe.select_atoms(f"{protein_selection()} and name CA")
        if len(reference) >= 3:
            universe._kinship_align_reference = reference.positions.copy()
        progress(f"Assigning ligand atoms across {len(frame_indices)} frames")

    pair_keys = {
        (int(water.number), (str(ligand.name).upper(), ligand.number))
        for _index, ligand, water, _kind in wanted
    }
    hbond_keys = {
        (int(water.number), (str(ligand.name).upper(), ligand.number))
        for _index, ligand, water, kind in wanted
        if kind == InteractionType.HBOND
    }
    counts: Dict[tuple, Dict[str, int]] = {key: {} for key in pair_keys}
    for frame_index in frame_indices:
        universe.trajectory[frame_index]
        _align_to_first_frame(universe)
        waters = universe.select_atoms(water_selection)
        if len(waters) == 0:
            continue
        assignments, _, _ = assign_waters_to_sites(
            waters.positions, sites, site_cutoff
        )
        for site_id, ligand_key in pair_keys:
            site_atoms = waters[assignments == site_id]
            ligand_atoms = ligand_groups.get(ligand_key)
            if len(site_atoms) == 0 or ligand_atoms is None or len(ligand_atoms) == 0:
                continue
            bucket = counts[(site_id, ligand_key)]
            if (site_id, ligand_key) in hbond_keys:
                for name in _hbond_ligand_names(
                    ligand_residues.get(ligand_key, []),
                    site_atoms.residues.atoms,
                ):
                    bucket[name] = bucket.get(name, 0) + 1
                continue
            distances = np.linalg.norm(
                ligand_atoms.positions[:, None, :] - site_atoms.positions[None, :, :],
                axis=2,
            )
            closest = distances.min(axis=1)
            limit = float(closest.min()) + 0.5
            for atom, distance in zip(ligand_atoms, closest):
                if distance <= contact_cutoff and distance <= limit:
                    name = atom.name.strip()
                    bucket[name] = bucket.get(name, 0) + 1

    if hasattr(universe, "_kinship_align_reference"):
        del universe._kinship_align_reference
    if frame_indices:
        universe.trajectory[frame_indices[0]]

    updated = list(interactions)
    for index, ligand, water, _kind in wanted:
        key = (int(water.number), (str(ligand.name).upper(), ligand.number))
        ranked = sorted(counts.get(key, {}).items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            continue
        updated[index] = replace(
            interactions[index],
            metadata={
                **interactions[index].metadata,
                "ligand_atoms": [name for name, _count in ranked],
            },
        )
    return updated
