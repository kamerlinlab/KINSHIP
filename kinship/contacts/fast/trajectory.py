"""Fast vectorized trajectory orchestration."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import warnings
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.coordinates.memory import MemoryReader

from kinship.contacts.constants import SITE_CUTOFF
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.options import water_shell_clause
from kinship.chemistry.ligand import install_ligand_chemistry
from kinship.contacts.selections import solute_selection, whole_molecule_check
from kinship.core.progress import progress
from kinship.contacts.fast.active_region import (
    abort_if_too_many_waters,
    active_region_selections,
    inspect_water_trajectory,
    solute_heavy_selection,
    water_molecule_count,
)
from kinship.contacts.fast.config import FastConfig
from kinship.contacts.fast.frame_geometry import (
    build_residue_context,
    detect_frame_geometry,
    score_frame_pairs,
)
from kinship.contacts.fast.hbonds import map_hbonds, water_region_selection
from kinship.contacts.fast.hits import (
    KIND_CATPI,
    KIND_CLUSTERED,
    KIND_CONTACT,
    KIND_PIPI,
    FrameHits,
    HitRecorder,
    load_kept_scores,
    merge_traces,
)
from kinship.contacts.fast.result_builder import build_fast_result
from kinship.contacts.fast.water import remap_frame_contacts_to_sites, water_atom_contact_ids
from kinship.contacts.interaction_types import InteractionType
from kinship.watcon.density import compute_density_sites

logger = logging.getLogger(__name__)


def analyze_trajectory_fast(
    analyzer,
    universe: Universe,
    first_res: int,
    last_res: int,
    source_file: str,
    stride: int = 1,
    include_waters: bool = False,
    water_mode: str = "individual",
    water_shell_radius: Optional[float] = 8.0,
    water_names: dict = None,
    n_jobs: int = 1,
    topology: Optional[str] = None,
    trajectory: Optional[str] = None,
    ligand_selection: Optional[str] = None,
    ligand_chemistry=None,
    active_region: Optional[str] = None,
    active_region_radius: float = 8.0,
    active_region_com: bool = False,
    active_region_only: bool = True,
    site_density_threshold: float = 1.0,
    site_grid_spacing: float = 0.5,
    site_output: Optional[str] = "water_density",
    site_cutoff: float = SITE_CUTOFF,
    water_model: str = "TIP3P",
    scratch_dir: Optional[str] = None,
    verbose: bool = True,
) -> ContactResult:
    """Fast vectorized trajectory analysis (KIF-style)."""
    n_frames = len(universe.trajectory)
    frame_indices = list(range(0, n_frames, stride))
    trajectory_length = len(frame_indices)
    water_names = tuple(water_names or ())
    # Fast analysis keys residues by number; ligand numbers are unique there.
    ligand_chemistry = dict(ligand_chemistry or {})
    ligands_by_resid = {resid: chemistry for (resid, _), chemistry in ligand_chemistry.items()}

    # Fail before the H-bond and density passes; every scored frame is checked again.
    universe.trajectory[frame_indices[0]]
    whole_molecule_check(universe, ligand_selection, include_waters, water_names)(frame_indices[0])

    biggest_protein_res = max(universe.select_atoms("protein and name CA").resids)
    biggest_res = min(last_res, biggest_protein_res)

    protein_selection = None
    water_selection = None
    hbond_selection = None
    restrict_region = active_region_only and active_region
    if restrict_region:
        protein_selection, water_selection, hbond_selection = active_region_selections(
            universe,
            active_region,
            active_region_radius,
            use_com=active_region_com,
            water_names=water_names,
            ligand_selection=ligand_selection,
        )
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(protein_selection, first_res, biggest_res, ligand_selection)
    )
    water_heavy = _water_atomgroup(
        universe,
        water_names,
        include_waters=include_waters,
        selection=water_selection if restrict_region else None,
        water_shell_radius=water_shell_radius,
        ligand_selection=ligand_selection,
    )

    if include_waters and water_heavy is not None and water_mode != "clustered":
        inspect_water_trajectory(universe, water_heavy)

    if include_waters and water_heavy is not None and len(protein_heavy) and len(water_heavy) == 0:
        return ContactResult(
            interactions=[],
            scores=pd.DataFrame(),
            scoring_type=analyzer.scorer.name,
            source_file=source_file,
            metadata={"first_res": first_res, "last_res": last_res, "n_frames": 0, "n_jobs": n_jobs},
        )

    work_dir = scratch_dir or os.getcwd()
    os.makedirs(work_dir, exist_ok=True)
    scratch_dir = tempfile.mkdtemp(prefix="kinship-", dir=work_dir)
    cluster_centers_dict = {}
    aligned_trajectory = None
    score_universe = universe
    try:
        if include_waters and water_mode == "clustered":
            logger.info("Computing water density sites...")
            oxygen_selection = f"({water_selection}) and name O*" if water_selection else None
            site_offset = int(universe.residues.resids.max()) + 1
            density_result = compute_density_sites(
                universe,
                water_names,
                water_selection=oxygen_selection,
                site_density_threshold=site_density_threshold,
                site_grid_spacing=site_grid_spacing,
                site_output=site_output,
                site_cutoff=site_cutoff,
                site_id_offset=site_offset,
                water_model=water_model,
                retain_observations=False,
                scratch_dir=scratch_dir,
                topology=topology or source_file,
            )
            cluster_centers_dict = {
                site_offset + index: center
                for index, center in enumerate(density_result.centers.values())
            }
            aligned_trajectory = (density_result.metadata or {}).get("aligned_trajectory")
            density_meta = density_result.metadata or {}
            logger.info(
                "Found %s water density sites (max %.3f bulk, threshold %.3f)",
                len(cluster_centers_dict),
                float(density_meta.get("max_count", 0.0)),
                float(density_meta.get("site_density_threshold", site_density_threshold)),
            )
            if density_meta.get("density_dx"):
                logger.info(
                    "Wrote water density grid to %s and hotspots to %s",
                    density_meta["density_dx"],
                    density_meta["density_sites"],
                )

        (
            residue_names,
            aromatic_residues,
            cationic_residues,
            pipi_candidate_pairs,
            catpi_candidate_pairs,
        ) = build_residue_context(
            universe,
            first_res,
            biggest_res,
            analyzer.min_sequence_separation,
            water_names=water_names,
            ligand_chemistry=ligands_by_resid,
        )
        logger.info(
            "Found %s aromatic residues, %s cationic residues",
            len(aromatic_residues),
            len(cationic_residues),
        )

        topology_path = topology or source_file
        trajectory_path = aligned_trajectory or _trajectory_filename(universe, trajectory)
        use_parallel = (
            n_jobs != 1
            and trajectory_length > 1
            and _can_parallelize(universe, topology_path, trajectory_path)
        )
        if n_jobs != 1 and trajectory_length > 1 and not use_parallel:
            warnings.warn(
                "n_jobs>1 needs on-disk topology/trajectory files; running sequentially.",
                UserWarning,
            )
        if aligned_trajectory and not use_parallel:
            score_universe = Universe(topology_path, aligned_trajectory)
            install_ligand_chemistry(score_universe, ligand_chemistry)
            protein_heavy = score_universe.select_atoms(
                solute_heavy_selection(
                    protein_selection, first_res, biggest_res, ligand_selection
                )
            )
            water_heavy = _water_atomgroup(
                score_universe,
                water_names,
                include_waters=include_waters,
                selection=water_selection if restrict_region else None,
                water_shell_radius=water_shell_radius,
                ligand_selection=ligand_selection,
            )

        logger.info("Running H-bond analysis on trajectory...")
        if not hbond_selection:
            hbond_selection = (
                water_region_selection(water_names, water_shell_radius, ligand_selection)
                if include_waters
                else solute_selection(ligand_selection)
            )
        hbond_map = map_hbonds(
            score_universe if aligned_trajectory else universe,
            hbond_selection,
            stride,
            n_jobs if use_parallel else 1,
            topology=topology_path,
            trajectory=trajectory_path,
            water_names=water_names if include_waters else None,
        )
        logger.info("Found %s H-bond pairs", len(hbond_map))

        config = FastConfig(
            first_res=first_res,
            biggest_res=biggest_res,
            include_waters=include_waters,
            water_mode=water_mode,
            water_shell_radius=water_shell_radius,
            water_names=water_names,
            min_sequence_separation=analyzer.min_sequence_separation,
            scorer=analyzer.scorer,
            pipi_candidate_pairs=tuple(pipi_candidate_pairs),
            catpi_candidate_pairs=tuple(catpi_candidate_pairs),
            pipi_detector=analyzer.detectors.get(InteractionType.PI_PI),
            catpi_detector=analyzer.detectors.get(InteractionType.CATION_PI),
            cluster_centers=cluster_centers_dict,
            hbond_pairs=frozenset(hbond_map.keys()),
            protein_selection=protein_selection,
            water_selection=water_selection,
            ligand_selection=ligand_selection,
            ligand_chemistry=ligand_chemistry,
            scratch_dir=scratch_dir,
            site_cutoff=site_cutoff,
            verbose=verbose,
        )
        progress(
            f"Analyzing contacts across {trajectory_length} frames"
            + (f" with {n_jobs} processes..." if n_jobs != 1 else "..."),
            verbose=verbose,
        )
        if use_parallel:
            chunk_results = _score_frames_parallel(
                topology_path, trajectory_path, frame_indices, n_jobs, config
            )
        else:
            chunk_results = [
                _score_frame_chunk(
                    score_universe, protein_heavy, water_heavy, frame_indices, config
                )
            ]

        traces = merge_traces(chunk["traces"] for chunk in chunk_results)
        load_kept_scores([chunk["hit_log"] for chunk in chunk_results], traces, trajectory_length)
        clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}
        clustered_hbond_pairs: Set[Tuple[int, int]] = set()
        for chunk in chunk_results:
            for pair, waters in chunk["contributing_waters"].items():
                clustered_pair_to_water_resids.setdefault(pair, set()).update(waters)
            clustered_hbond_pairs.update(chunk["clustered_hbond_pairs"])

        result = build_fast_result(
            analyzer=analyzer,
            universe=score_universe,
            source_file=source_file,
            first_res=first_res,
            last_res=last_res,
            n_frames=n_frames,
            stride=stride,
            trajectory_length=trajectory_length,
            include_waters=include_waters,
            water_mode=water_mode,
            residue_names=residue_names,
            protein_resids=chunk_results[-1]["protein_resids"],
            hbond_map=hbond_map,
            all_contact_scores=traces[KIND_CONTACT],
            clustered_contact_scores=traces[KIND_CLUSTERED],
            clustered_pair_to_water_resids=clustered_pair_to_water_resids,
            clustered_hbond_pairs=clustered_hbond_pairs,
            cluster_centers_dict=cluster_centers_dict,
            pipi_detections=traces[KIND_PIPI],
            catpi_detections=traces[KIND_CATPI],
            n_jobs=n_jobs,
            verbose=verbose,
            ligand_chemistry=ligands_by_resid,
        )
    except BaseException:
        print(f"Analysis failed; scratch files kept for inspection:\n  {scratch_dir}")
        raise

    shutil.rmtree(scratch_dir, ignore_errors=True)
    return result


def _water_atomgroup(
    universe,
    water_names,
    *,
    include_waters: bool,
    selection: Optional[str],
    water_shell_radius: Optional[float],
    ligand_selection: Optional[str] = None,
):
    """Heavy atoms of the waters included in this run, or None."""
    if not include_waters:
        return None
    if selection:
        return universe.select_atoms(selection, updating=True)
    names = " ".join(water_names)
    shell = water_shell_clause(water_shell_radius, ligand_selection)
    return universe.select_atoms(
        f"resname {names} and not name H*{shell}",
        updating=True,
    )


def _trajectory_filename(universe: Universe, trajectory: Optional[str]) -> Optional[str]:
    path = trajectory or getattr(universe.trajectory, "filename", None)
    if isinstance(path, (list, tuple)):
        path = path[0] if path else None
    if isinstance(path, bytes):
        path = path.decode()
    return path


def _can_parallelize(universe: Universe, topology: Optional[str], trajectory: Optional[str]) -> bool:
    if not topology or not trajectory:
        return False
    if isinstance(universe.trajectory, MemoryReader):
        return False
    return True


def _split_chunks(items: List[int], n_jobs: int) -> List[List[int]]:
    from kinship.contacts.options import cpu_count

    n_items = len(items)
    n_jobs = max(1, min(cpu_count(n_jobs), n_items))
    sizes = [n_items // n_jobs] * n_jobs
    for index in range(n_items % n_jobs):
        sizes[index] += 1
    chunks = []
    start = 0
    for size in sizes:
        if size:
            chunks.append(items[start:start + size])
        start += size
    return chunks


def _score_frames_parallel(topology, trajectory, frame_indices, n_jobs, config: FastConfig):
    from kinship.contacts.fast.parallel import run_parallel

    tasks = []
    first_position = 0
    for chunk in _split_chunks(frame_indices, n_jobs):
        tasks.append((_score_frames_worker, (topology, trajectory, chunk, first_position, config)))
        first_position += len(chunk)
    return run_parallel(tasks, n_jobs, status_dir=config.scratch_dir, verbose=config.verbose)


def _score_frames_worker(topology, trajectory, frame_indices, first_position, config: FastConfig):
    from kinship.contacts.fast.parallel import worker_universe

    universe = worker_universe(topology, trajectory)
    install_ligand_chemistry(universe, config.ligand_chemistry)
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(
            config.protein_selection,
            config.first_res,
            config.biggest_res,
            config.ligand_selection,
        )
    )
    water_heavy = _water_atomgroup(
        universe,
        config.water_names,
        include_waters=config.include_waters,
        selection=config.water_selection,
        water_shell_radius=config.water_shell_radius,
        ligand_selection=config.ligand_selection,
    )
    return _score_frame_chunk(universe, protein_heavy, water_heavy, frame_indices, config, first_position)


def _score_frame_chunk(
    universe,
    protein_heavy,
    water_heavy,
    frame_indices,
    config: FastConfig,
    first_position: int = 0,
):
    n_local = len(frame_indices)
    recorder = HitRecorder(os.path.join(config.scratch_dir, f"hits-{first_position}.bin"))
    contributing_waters = {}
    clustered_hbond_pairs = set()
    solute_resids = protein_heavy.resids
    sequence_resids = universe.select_atoms("protein").resids
    # Waters have contact IDs above WATER_CONTACT_ID_BASE, so they are never solute IDs.
    solute_ids = {int(resid) for resid in np.asarray(solute_resids).ravel()}
    frame_scores = {}
    frame_minima = {}
    check_whole = whole_molecule_check(
        universe, config.ligand_selection, config.include_waters, config.water_names
    )

    for local_index, trajectory_index in enumerate(frame_indices):
        universe.trajectory[trajectory_index]
        check_whole(trajectory_index)
        if config.include_waters:
            water_positions = water_heavy.positions
            abort_if_too_many_waters(water_molecule_count(water_heavy))
            positions = np.vstack((protein_heavy.positions, water_positions))
            atom_resids = np.concatenate((protein_heavy.resids, water_atom_contact_ids(water_heavy)))
            water_contact_ids = water_atom_contact_ids(water_heavy)
        else:
            water_positions = None
            positions = protein_heavy.positions
            atom_resids = protein_heavy.resids
            water_contact_ids = None

        score_frame_pairs(
            positions=positions,
            atom_resids=atom_resids,
            protein_resids=sequence_resids,
            min_sequence_separation=config.min_sequence_separation,
            scorer=config.scorer,
            frame_scores=frame_scores,
            frame_minima=frame_minima,
        )
        hits = FrameHits()
        detect_frame_geometry(
            universe=universe,
            pipi_candidates=config.pipi_candidate_pairs,
            pipi_detector=config.pipi_detector,
            catpi_candidates=config.catpi_candidate_pairs,
            catpi_detector=config.catpi_detector,
            hits=hits,
        )
        if config.include_waters and config.water_mode == "clustered":
            remap_frame_contacts_to_sites(
                water_positions=water_positions,
                water_resids=water_contact_ids,
                site_centers=config.cluster_centers,
                cutoff=config.site_cutoff,
                frame_scores=frame_scores,
                frame_distances=frame_minima,
                hits=hits,
                contributing_waters=contributing_waters,
                hbond_pairs=config.hbond_pairs,
                clustered_hbond_pairs=clustered_hbond_pairs,
            )
            kept_scores = {
                pair: score
                for pair, score in frame_scores.items()
                if pair[0] in solute_ids and pair[1] in solute_ids
            }
        else:
            kept_scores = frame_scores
        for pair, score in kept_scores.items():
            hits.add(KIND_CONTACT, pair, score, frame_minima.get(pair))
        recorder.record(first_position + local_index, hits)
        if (local_index + 1) % 100 == 0:
            progress(
                f"  Processed {local_index + 1}/{n_local} frames...",
                verbose=config.verbose,
            )

    recorder.close()
    return {
        "protein_resids": solute_resids,
        "traces": recorder.traces,
        "contributing_waters": contributing_waters,
        "clustered_hbond_pairs": clustered_hbond_pairs,
        "hit_log": recorder.path,
    }
