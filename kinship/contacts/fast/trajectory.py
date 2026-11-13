"""Fast vectorized trajectory orchestration."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import warnings
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from MDAnalysis import Universe
from MDAnalysis.coordinates.memory import MemoryReader

from kinship.core.contact_result import ContactResult
from kinship.contacts.options import AnalysisOptions
from kinship.chemistry.ligand import install_ligand_chemistry
from kinship.contacts.selections import protein_selection, solute_selection
from kinship.core.progress import progress
from kinship.contacts.fast.active_region import solute_heavy_selection
from kinship.water.limits import (
    abort_if_too_many_waters,
    inspect_water_trajectory,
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
from kinship.core.interaction_types import InteractionType
from kinship.water.density import compute_density_sites

logger = logging.getLogger(__name__)


def analyze_trajectory_fast(
    analyzer,
    universe: Universe,
    source_file: str,
    options: AnalysisOptions,
    *,
    topology: Optional[str] = None,
    trajectory=None,
    ligand_selection: Optional[str] = None,
    ligand_chemistry=None,
) -> ContactResult:
    """Fast vectorized trajectory analysis (KIF-style)."""
    n_frames = len(universe.trajectory)
    frame_indices = list(range(0, n_frames, options.stride))
    trajectory_length = len(frame_indices)
    # Fast analysis keys residues by number; ligand numbers are unique there.
    ligand_chemistry = dict(ligand_chemistry or {})
    ligands_by_resid = {resid: chemistry for (resid, _), chemistry in ligand_chemistry.items()}

    biggest_protein_res = max(universe.select_atoms(f"{protein_selection()} and name CA").resids)
    biggest_res = min(options.last_res, biggest_protein_res)

    # An active region limits the waters; solute contacts are scored everywhere.
    region_waters, hbond_selection = options.region_selections(universe, ligand_selection)
    water_selection = options.water_heavy_selection(universe, ligand_selection)
    solute_heavy = solute_heavy_selection(options.first_res, biggest_res, ligand_selection)
    protein_heavy = universe.select_atoms(solute_heavy)
    water_heavy = _water_atomgroup(universe, water_selection)

    if water_heavy is not None and not options.clustered:
        inspect_water_trajectory(universe, water_heavy, step=options.stride)

    work_dir = options.scratch_dir or os.getcwd()
    os.makedirs(work_dir, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix="kinship-", dir=work_dir)
    cluster_centers_dict = {}
    aligned_trajectory = None
    score_universe = universe
    try:
        if options.clustered:
            logger.info("Computing water density sites...")
            site_offset = int(universe.residues.resids.max()) + 1
            density_result = compute_density_sites(
                universe,
                options.water_names,
                water_selection=f"({region_waters}) and name O*" if region_waters else None,
                site_density_threshold=options.site_density_threshold,
                site_grid_spacing=options.site_grid_spacing,
                site_output=options.site_output,
                site_cutoff=options.site_cutoff,
                site_id_offset=site_offset,
                water_model=options.water_model,
                retain_observations=False,
                scratch_dir=run_dir,
                topology=topology or source_file,
                step=options.stride,
            )
            cluster_centers_dict = {
                site_offset + index: center
                for index, center in enumerate(density_result.centers.values())
            }
            aligned_trajectory = (density_result.metadata or {}).get("aligned_trajectory")
            if aligned_trajectory:
                # The aligned trajectory holds only the strided frames.
                frame_indices = list(range(trajectory_length))
            density_meta = density_result.metadata or {}
            logger.info(
                "Found %s water density sites (max %.3f bulk, threshold %.3f)",
                len(cluster_centers_dict),
                float(density_meta.get("max_count", 0.0)),
                float(density_meta.get("site_density_threshold", options.site_density_threshold)),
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
            options.first_res,
            biggest_res,
            analyzer.min_sequence_separation,
            water_names=options.water_names,
            ligand_chemistry=ligands_by_resid,
        )
        logger.info(
            "Found %s aromatic residues, %s cationic residues",
            len(aromatic_residues),
            len(cationic_residues),
        )

        topology_path = topology or source_file
        trajectory_path = aligned_trajectory or _trajectory_filename(universe, trajectory)
        n_jobs = options.n_jobs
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
            protein_heavy = score_universe.select_atoms(solute_heavy)
            water_heavy = _water_atomgroup(score_universe, water_selection)

        logger.info("Running H-bond analysis on trajectory...")
        if not hbond_selection:
            hbond_selection = (
                water_region_selection(options.water_names, options.water_shell_radius, ligand_selection)
                if options.include_waters
                else solute_selection(ligand_selection)
            )
        hbond_map = map_hbonds(
            score_universe if aligned_trajectory else universe,
            hbond_selection,
            1 if aligned_trajectory else options.stride,
            n_jobs if use_parallel else 1,
            topology=topology_path,
            trajectory=trajectory_path,
            water_names=options.water_names if options.include_waters else None,
        )
        logger.info("Found %s H-bond pairs", len(hbond_map))

        config = FastConfig(
            options=options,
            biggest_res=biggest_res,
            min_sequence_separation=analyzer.min_sequence_separation,
            scorer=analyzer.scorer,
            pipi_candidate_pairs=tuple(pipi_candidate_pairs),
            catpi_candidate_pairs=tuple(catpi_candidate_pairs),
            pipi_detector=analyzer.detectors.get(InteractionType.PI_PI),
            catpi_detector=analyzer.detectors.get(InteractionType.CATION_PI),
            cluster_centers=cluster_centers_dict,
            hbond_pairs=frozenset(hbond_map.keys()),
            water_selection=water_selection,
            ligand_selection=ligand_selection,
            ligand_chemistry=ligand_chemistry,
            run_dir=run_dir,
        )
        progress(
            f"Analyzing contacts across {trajectory_length} frames"
            + (f" with {n_jobs} processes..." if n_jobs != 1 else "..."),
            verbose=options.verbose,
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
            first_res=options.first_res,
            last_res=options.last_res,
            n_frames=n_frames,
            stride=options.stride,
            trajectory_length=trajectory_length,
            include_waters=options.include_waters,
            water_mode=options.water_mode,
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
            verbose=options.verbose,
            ligand_chemistry=ligands_by_resid,
            water_contacts_only=options.water_contacts_only and options.include_waters,
        )
    except BaseException:
        print(f"Analysis failed; scratch files kept for inspection:\n  {run_dir}")
        raise

    shutil.rmtree(run_dir, ignore_errors=True)
    return result


def _water_atomgroup(universe, selection: Optional[str]):
    """Heavy atoms of the analyzed waters, re-evaluated each frame; None without waters."""
    return universe.select_atoms(selection, updating=True) if selection else None


def _trajectory_filename(universe: Universe, trajectory):
    """The trajectory file, or a tuple of files read back to back, for worker processes."""
    path = trajectory
    if path is None:
        reader = universe.trajectory
        # A multi-file Universe has a ChainReader: ``filenames`` (an array)
        # lists every file, while its ``filename`` is only the first.
        filenames = getattr(reader, "filenames", None)
        path = list(filenames) if filenames is not None else getattr(reader, "filename", None)
    if isinstance(path, (list, tuple)):
        return tuple(str(item) for item in path) or None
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
    return run_parallel(tasks, n_jobs, status_dir=config.run_dir, verbose=config.options.verbose)


def _score_frames_worker(topology, trajectory, frame_indices, first_position, config: FastConfig):
    from kinship.contacts.fast.parallel import worker_universe

    universe = worker_universe(topology, trajectory)
    install_ligand_chemistry(universe, config.ligand_chemistry)
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(config.options.first_res, config.biggest_res, config.ligand_selection)
    )
    water_heavy = _water_atomgroup(universe, config.water_selection)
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
    options = config.options
    recorder = HitRecorder(os.path.join(config.run_dir, f"hits-{first_position}.bin"))
    contributing_waters = {}
    clustered_hbond_pairs = set()
    solute_resids = protein_heavy.resids
    sequence_resids = universe.select_atoms(protein_selection()).resids
    # Waters have contact IDs above WATER_CONTACT_ID_BASE, so they are never solute IDs.
    solute_ids = {int(resid) for resid in np.asarray(solute_resids).ravel()}
    frame_scores = {}
    frame_minima = {}

    for local_index, trajectory_index in enumerate(frame_indices):
        universe.trajectory[trajectory_index]
        if options.include_waters:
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
        if options.clustered:
            remap_frame_contacts_to_sites(
                water_positions=water_positions,
                water_resids=water_contact_ids,
                site_centers=config.cluster_centers,
                cutoff=options.site_cutoff,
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
                verbose=options.verbose,
            )

    recorder.close()
    return {
        "protein_resids": solute_resids,
        "traces": recorder.traces,
        "contributing_waters": contributing_waters,
        "clustered_hbond_pairs": clustered_hbond_pairs,
        "hit_log": recorder.path,
    }
