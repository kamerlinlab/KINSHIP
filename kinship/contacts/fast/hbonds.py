"""Hydrogen-bond indexing for fast trajectory analysis."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
    HydrogenBondAnalysis as HBA,
)

HbondMap = Dict[Tuple[int, int], Tuple[str, str]]

# Frames per HydrogenBondAnalysis run. Bounds the observation table held at once.
HBOND_BLOCK_FRAMES = 500

_HYDROGEN = "(prop mass > 0.9 and prop mass < 1.1 and prop charge > 0.3)"


def hbond_selections(universe, selection: str) -> Optional[Tuple[str, str, str]]:
    """Donor, hydrogen, and acceptor selections inside ``selection``.

    Atoms are chosen by mass and charge, so a prepped PQR without a bond table
    still works: passing ``donors_sel`` makes donor-hydrogen pairs
    distance-based. The selections are re-evaluated on every frame, so a
    ``sphzone`` region stays a region instead of growing to the whole box.
    Whole residues are kept, so a water whose oxygen is inside the region
    keeps its hydrogens.
    """
    atoms = universe.select_atoms(selection)
    if len(atoms) == 0 or not hasattr(atoms, "masses") or not hasattr(atoms, "charges"):
        return None
    region = f"(same residue as ({selection}))"
    donors = f"{region} and not {_HYDROGEN}"
    hydrogens = f"{region} and {_HYDROGEN}"
    acceptors = f"{region} and prop charge < -0.5"
    if any(len(universe.select_atoms(text)) == 0 for text in (donors, hydrogens, acceptors)):
        return None
    return donors, hydrogens, acceptors


def _contact_ids(universe, water_names: Optional[Sequence[str]] = None) -> np.ndarray:
    """Residue numbers used as contact keys; waters are shifted off the solute range."""
    from kinship.contacts.constants import WATER_CONTACT_ID_BASE

    ids = np.asarray(universe.atoms.resids, dtype=np.int64)
    if not water_names:
        return ids
    is_water = np.isin(universe.atoms.resnames, list(water_names))
    if not is_water.any():
        return ids
    ids = ids.copy()
    ids[is_water] = WATER_CONTACT_ID_BASE + universe.atoms.resindices[is_water]
    return ids


def _parts_by_residue(universe, observations, water_names: Optional[Sequence[str]] = None) -> HbondMap:
    """Residue pair -> (main chain or side chain) parts. The last observation wins."""
    hbond_map: HbondMap = {}
    if len(observations) == 0:
        return hbond_map
    observations = np.asarray(observations)
    donors = observations[:, 1].astype(np.int64)
    acceptors = observations[:, 3].astype(np.int64)
    resids = _contact_ids(universe, water_names)
    names = universe.atoms.names
    donor_resids = resids[donors]
    acceptor_resids = resids[acceptors]
    donor_parts = np.where(names[donors] == "N", "mc", "sc")
    acceptor_parts = np.where(np.isin(names[acceptors], ("O", "OXT")), "mc", "sc")
    for donor_resid, donor_part, acceptor_resid, acceptor_part in zip(
        donor_resids.tolist(), donor_parts.tolist(), acceptor_resids.tolist(), acceptor_parts.tolist()
    ):
        if donor_resid <= acceptor_resid:
            hbond_map[(donor_resid, acceptor_resid)] = (donor_part, acceptor_part)
        else:
            hbond_map[(acceptor_resid, donor_resid)] = (acceptor_part, donor_part)
    return hbond_map


def _hbond_block(universe, selections, frames: Sequence[int], water_names=None) -> HbondMap:
    donors, hydrogens, acceptors = selections
    analysis = HBA(
        universe=universe,
        donors_sel=donors,
        hydrogens_sel=hydrogens,
        acceptors_sel=acceptors,
    )
    analysis.run(frames=list(frames))
    return _parts_by_residue(universe, analysis.results.hbonds, water_names)


def _hbond_block_worker(topology: str, trajectory: str, selections, frames, water_names) -> HbondMap:
    from kinship.contacts.fast.parallel import worker_universe

    return _hbond_block(worker_universe(topology, trajectory), selections, frames, water_names)


def map_hbonds(
    universe,
    selection: str,
    stride: int = 1,
    n_jobs: int = 1,
    *,
    topology: Optional[str] = None,
    trajectory: Optional[str] = None,
    water_names: Optional[Sequence[str]] = None,
) -> HbondMap:
    """Index residue pairs that hydrogen-bond on any analyzed frame.

    Frames are split into blocks. With ``n_jobs != 1`` and on-disk
    ``topology``/``trajectory`` files, blocks run in worker processes that
    each open their own Universe.
    """
    selections = hbond_selections(universe, selection)
    if selections is None:
        return {}
    frames = list(range(0, len(universe.trajectory), stride))
    parallel = n_jobs != 1 and len(frames) > 1 and topology and trajectory
    workers = 1
    if parallel:
        from kinship.contacts.fast.parallel import worker_count

        workers = worker_count(n_jobs, len(frames))
    size = max(1, min(HBOND_BLOCK_FRAMES, math.ceil(len(frames) / workers)))
    blocks = [frames[start:start + size] for start in range(0, len(frames), size)]

    if parallel and len(blocks) > 1:
        from kinship.contacts.fast.parallel import run_parallel

        maps = run_parallel(
            [
                (_hbond_block_worker, (topology, trajectory, selections, block, water_names))
                for block in blocks
            ],
            n_jobs,
        )
    else:
        maps = [_hbond_block(universe, selections, block, water_names) for block in blocks]

    hbond_map: HbondMap = {}
    for block_map in maps:
        hbond_map.update(block_map)
    return hbond_map


def water_region_selection(
    water_names,
    water_shell_radius: float | None = 8.0,
    ligand_selection: str | None = None,
) -> str:
    """Solute plus the waters scored when no active region is set."""
    from kinship.contacts.options import water_shell_clause
    from kinship.contacts.selections import solute_selection

    waters = " ".join(str(name) for name in water_names)
    shell = water_shell_clause(water_shell_radius, ligand_selection)
    return f"({solute_selection(ligand_selection)} or (resname {waters}{shell}))"


def determine_hbond_pairs(universe, stride: int = 1, n_jobs: int = 1, **paths) -> HbondMap:
    """Index protein H-bond residue pairs over the selected frames."""
    from kinship.contacts.selections import protein_selection

    return map_hbonds(universe, protein_selection(), stride, n_jobs, **paths)


def determine_water_region_hbond_pairs(
    universe,
    water_names,
    water_shell_radius: float | None = 8.0,
    stride: int = 1,
    n_jobs: int = 1,
    **paths,
) -> HbondMap:
    """Index H-bonds in protein plus the configured water region."""
    from kinship.contacts.fast.active_region import abort_if_water_group_too_large
    from kinship.contacts.options import water_shell_clause

    waters = " ".join(str(name) for name in water_names)
    shell = f"resname {waters}{water_shell_clause(water_shell_radius)}"
    abort_if_water_group_too_large(universe, universe.select_atoms(shell, updating=True))
    selection = water_region_selection(water_names, water_shell_radius)
    return map_hbonds(universe, selection, stride, n_jobs, water_names=water_names, **paths)
