"""Hydrogen-bond indexing for fast trajectory analysis."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import (
    HydrogenBondAnalysis as HBA,
)

from kinship.contacts.fast.pairs import atom_part_bits
from kinship.contacts.fast.parallel import worker_count
from kinship.contacts.options import water_shell_clause
from kinship.contacts.selections import solute_selection
from kinship.contacts.trajectory_run import run_frame_blocks
from kinship.core.constants import WATER_CONTACT_ID_BASE

# Residue pair (lower id first) -> part bits (``pairs.PART_BITS``) of each residue's H-bonding atoms.
HbondMap = Dict[Tuple[int, int], Tuple[int, int]]

# Frames per HydrogenBondAnalysis run. Bounds the observation table held at once.
HBOND_BLOCK_FRAMES = 500

# Charges alone do not separate these atoms across force fields: the backbone
# amide H is +0.27 in AMBER ff14SB and +0.30 in OPLS-AA, and OPLS-AA gives the
# backbone N and O the same -0.50. Element (by name) decides instead.
# Hydrogens by name or mass; hydrogen mass repartitioning makes H about 3 u.
_HYDROGEN = "(name H* or (prop mass > 0.9 and prop mass < 1.1))"
# Donors are N, O, and S; a donor needs a hydrogen within 1.2 Å, so C-H never counts.
_DONOR = "(name N* O* S* and prop mass > 0.5)"
# Every oxygen without a positive charge accepts, as in the detailed path (a
# TIP4P oxygen carries no charge); other atoms need a charge below -0.5.
# Massless virtual sites (TIP4P MW, lone pairs) neither donate nor accept.
_ACCEPTOR = "(prop mass > 0.5 and ((name O* and prop charge <= 0) or prop charge < -0.5))"


def hbond_selections(universe, selection: str) -> Optional[Tuple[str, str, str]]:
    """Donor, hydrogen, and acceptor selections inside ``selection``.

    Atoms are chosen by name, mass, and charge, so a prepped PQR without a bond
    table still works: passing ``donors_sel`` makes donor-hydrogen pairs
    distance-based. The selections are re-evaluated on every frame, so a
    ``sphzone`` region stays a region instead of growing to the whole box.
    Whole residues are kept, so a water whose oxygen is inside the region
    keeps its hydrogens.
    """
    atoms = universe.select_atoms(selection)
    if len(atoms) == 0 or not hasattr(atoms, "masses") or not hasattr(atoms, "charges"):
        return None
    region = f"(same residue as ({selection}))"
    donors = f"{region} and {_DONOR} and not {_HYDROGEN}"
    hydrogens = f"{region} and {_HYDROGEN}"
    acceptors = f"{region} and {_ACCEPTOR}"
    if any(len(universe.select_atoms(text)) == 0 for text in (donors, hydrogens, acceptors)):
        return None
    return donors, hydrogens, acceptors


def _contact_ids(universe, water_names: Optional[Sequence[str]] = None) -> np.ndarray:
    """Residue numbers used as contact keys; waters are shifted off the solute range."""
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
    """Residue pair -> part bits of the H-bonding atoms, combined over every observation.

    Ligand atoms get protein labels by name here; ligand endpoints become
    ``whole`` when the result is built.
    """
    hbond_map: HbondMap = {}
    if len(observations) == 0:
        return hbond_map
    observations = np.asarray(observations)
    donors = observations[:, 1].astype(np.int64)
    acceptors = observations[:, 3].astype(np.int64)
    resids = _contact_ids(universe, water_names)
    parts = atom_part_bits(universe.atoms)
    for donor_resid, donor_part, acceptor_resid, acceptor_part in zip(
        resids[donors].tolist(), parts[donors].tolist(), resids[acceptors].tolist(), parts[acceptors].tolist()
    ):
        if donor_resid <= acceptor_resid:
            add_hbond_parts(hbond_map, (donor_resid, acceptor_resid), (donor_part, acceptor_part))
        else:
            add_hbond_parts(hbond_map, (acceptor_resid, donor_resid), (acceptor_part, donor_part))
    return hbond_map


def add_hbond_parts(hbond_map: HbondMap, pair: Tuple[int, int], parts: Tuple[int, int]) -> None:
    previous = hbond_map.get(pair, (0, 0))
    hbond_map[pair] = (previous[0] | int(parts[0]), previous[1] | int(parts[1]))


def _hbond_frame_block(universe, frames: Sequence[int], _first_position, selections, water_names=None) -> HbondMap:
    donors, hydrogens, acceptors = selections
    analysis = HBA(
        universe=universe,
        donors_sel=donors,
        hydrogens_sel=hydrogens,
        acceptors_sel=acceptors,
    )
    analysis.run(frames=list(frames))
    return _parts_by_residue(universe, analysis.results.hbonds, water_names)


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
    files = (topology, trajectory) if n_jobs != 1 and len(frames) > 1 and topology and trajectory else None
    workers = worker_count(n_jobs, len(frames)) if files else 1
    size = max(1, min(HBOND_BLOCK_FRAMES, math.ceil(len(frames) / workers)))
    blocks = [frames[start:start + size] for start in range(0, len(frames), size)]
    maps = run_frame_blocks(
        universe, files, blocks, n_jobs, _hbond_frame_block, selections, water_names,
        stage="Finding hydrogen bonds",
    )

    hbond_map: HbondMap = {}
    for block_map in maps:
        for pair, parts in block_map.items():
            add_hbond_parts(hbond_map, pair, parts)
    return hbond_map


def water_region_selection(
    water_names,
    water_shell_radius: float | None = 8.0,
    ligand_selection: str | None = None,
) -> str:
    """Solute plus the waters scored when no active region is set."""
    waters = " ".join(str(name) for name in water_names)
    shell = water_shell_clause(water_shell_radius, ligand_selection)
    return f"({solute_selection(ligand_selection)} or (resname {waters}{shell}))"
