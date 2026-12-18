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
# Residue pair (lower id first) -> sorted positions, among the analyzed frames, where it H-bonds.
HbondFrames = Dict[Tuple[int, int], np.ndarray]

# Frames per HydrogenBondAnalysis run. Bounds the observation table held at once.
HBOND_BLOCK_FRAMES = 500
# The detailed H-bond detector's defaults: donor-acceptor within 3.5 Å and a
# D-H-A angle within 45° of linear.
HBOND_DA_CUTOFF = 3.5
HBOND_ANGLE_CUTOFF = 135.0
# Donor-hydrogen pairing distance. An S-H bond is about 1.34 Å, longer than
# MDAnalysis' 1.2 Å default, so a cysteine thiol would never donate; a
# non-bonded H...N/O stays above about 1.6 Å even in a strong H-bond.
_DH_CUTOFF = 1.4

# Charges alone do not separate these atoms across force fields: the backbone
# amide H is +0.27 in AMBER ff14SB and +0.30 in OPLS-AA, and OPLS-AA gives the
# backbone N and O the same -0.50. Element (by name) decides instead.
# Hydrogens by name or mass; hydrogen mass repartitioning makes H about 3 u.
_HYDROGEN = "(name H* or (prop mass > 0.9 and prop mass < 1.1))"
# Donors are N, O, and S; a donor needs a hydrogen within ``_DH_CUTOFF``, so C-H never counts.
_DONOR = "(name N* O* S* and prop mass > 0.5)"
# Every oxygen without a positive charge accepts, as in the detailed path (a
# TIP4P oxygen carries no charge); other atoms need a charge below -0.5.
# Massless virtual sites (TIP4P MW, lone pairs) neither donate nor accept.
_ACCEPTOR = "(prop mass > 0.5 and ((name O* and prop charge <= 0) or prop charge < -0.5))"
# A nitrogen bonded to a hydrogen (amide, amine, guanidinium, protonated
# histidine) donates but does not accept, as in the detailed acceptor tables,
# although force fields give it a charge below -0.5.
_NH_BOND = 1.2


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
    protonated = _protonated_nitrogens(universe, region)
    if len(protonated):
        acceptors += f" and not index {' '.join(str(index) for index in protonated)}"
    if any(len(universe.select_atoms(text)) == 0 for text in (donors, hydrogens, acceptors)):
        return None
    return donors, hydrogens, acceptors


def _protonated_nitrogens(universe, region: str) -> np.ndarray:
    """Indices of nitrogens in ``region`` with a hydrogen within ``_NH_BOND`` Å of them, on the current frame."""
    from MDAnalysis.lib.distances import capped_distance

    nitrogens = universe.select_atoms(f"{region} and name N* and prop mass > 0.5")
    if len(nitrogens) == 0:
        return np.empty(0, dtype=np.int64)
    hydrogens = nitrogens.residues.atoms.select_atoms(_HYDROGEN)
    if len(hydrogens) == 0:
        return np.empty(0, dtype=np.int64)
    pairs = capped_distance(
        nitrogens.positions,
        hydrogens.positions,
        _NH_BOND,
        box=universe.dimensions,
        return_distances=False,
    )
    return np.unique(nitrogens.indices[pairs[:, 0]]) if len(pairs) else np.empty(0, dtype=np.int64)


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


def _frames_by_residue(universe, observations, water_names=None) -> Dict[Tuple[int, int], set]:
    """Residue pair -> trajectory frames on which it H-bonds."""
    frames: Dict[Tuple[int, int], set] = {}
    if len(observations) == 0:
        return frames
    observations = np.asarray(observations)
    resids = _contact_ids(universe, water_names)
    donors = resids[observations[:, 1].astype(np.int64)]
    acceptors = resids[observations[:, 3].astype(np.int64)]
    for frame, first, second in zip(
        observations[:, 0].astype(np.int64).tolist(),
        np.minimum(donors, acceptors).tolist(),
        np.maximum(donors, acceptors).tolist(),
    ):
        frames.setdefault((first, second), set()).add(frame)
    return frames


def _hbond_frame_block(
    universe,
    frames: Sequence[int],
    _first_position,
    selections,
    water_names=None,
    criteria=(HBOND_DA_CUTOFF, HBOND_ANGLE_CUTOFF),
):
    donors, hydrogens, acceptors = selections
    analysis = HBA(
        universe=universe,
        donors_sel=donors,
        hydrogens_sel=hydrogens,
        acceptors_sel=acceptors,
        d_a_cutoff=criteria[0],
        d_h_a_angle_cutoff=criteria[1],
        d_h_cutoff=_DH_CUTOFF,
    )
    analysis.run(frames=list(frames))
    observations = analysis.results.hbonds
    return (
        _parts_by_residue(universe, observations, water_names),
        _frames_by_residue(universe, observations, water_names),
    )


def map_hbonds(
    universe,
    selection: str,
    stride: int = 1,
    n_jobs: int = 1,
    *,
    topology: Optional[str] = None,
    trajectory: Optional[str] = None,
    water_names: Optional[Sequence[str]] = None,
    with_frames: bool = False,
    d_a_cutoff: float = HBOND_DA_CUTOFF,
    angle_cutoff: float = HBOND_ANGLE_CUTOFF,
):
    """Index residue pairs that hydrogen-bond on any analyzed frame.

    Frames are split into blocks. With ``n_jobs != 1`` and on-disk
    ``topology``/``trajectory`` files, blocks run in worker processes that
    each open their own Universe. With ``with_frames``, returns
    ``(hbond_map, hbond_frames)``: ``hbond_frames`` gives each pair's
    positions among the analyzed frames (every ``stride``-th frame).
    An H-bond has its donor and acceptor within ``d_a_cutoff`` Å and a
    D-H-A angle of at least ``angle_cutoff`` degrees, as in the detailed
    detector.
    """
    selections = hbond_selections(universe, selection)
    if selections is None:
        return ({}, {}) if with_frames else {}

    frames = list(range(0, len(universe.trajectory), stride))
    files = (topology, trajectory) if n_jobs != 1 and len(frames) > 1 and topology and trajectory else None
    workers = worker_count(n_jobs, len(frames)) if files else 1
    size = max(1, min(HBOND_BLOCK_FRAMES, math.ceil(len(frames) / workers)))
    blocks = [frames[start:start + size] for start in range(0, len(frames), size)]
    maps = run_frame_blocks(
        universe, files, blocks, n_jobs, _hbond_frame_block, selections, water_names,
        (float(d_a_cutoff), float(angle_cutoff)),
        stage="Finding hydrogen bonds",
    )

    hbond_map: HbondMap = {}
    frames_by_pair: Dict[Tuple[int, int], set] = {}
    for block_map, block_frames in maps:
        for pair, parts in block_map.items():
            add_hbond_parts(hbond_map, pair, parts)
        for pair, pair_frames in block_frames.items():
            frames_by_pair.setdefault(pair, set()).update(pair_frames)
    if not with_frames:
        return hbond_map
    position_of = {frame: position for position, frame in enumerate(frames)}
    hbond_frames: HbondFrames = {
        pair: np.array(sorted(position_of[frame] for frame in pair_frames), dtype=np.int64)
        for pair, pair_frames in frames_by_pair.items()
    }
    return hbond_map, hbond_frames


def water_region_selection(
    water_names,
    water_shell_radius: float | None = 8.0,
    ligand_selection: str | None = None,
) -> str:
    """Solute plus the waters scored when no active region is set."""
    waters = " ".join(str(name) for name in water_names)
    shell = water_shell_clause(water_shell_radius, ligand_selection)
    return f"({solute_selection(ligand_selection)} or (resname {waters}{shell}))"
