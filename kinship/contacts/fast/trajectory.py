"""Fast vectorized trajectory orchestration."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from MDAnalysis import Universe

from kinship.core.contact_result import ContactResult
from kinship.contacts.options import AnalysisOptions
from kinship.chemistry.ligand import install_ligand_chemistry
from kinship.contacts.selections import protein_selection, solute_selection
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
    KIND_HALOGEN,
    KIND_METAL,
    KIND_PIPI,
    FrameHits,
    HitRecorder,
    load_kept_scores,
    merge_traces,
)
from kinship.contacts.fast.pairs import HYDROPHOBIC_CUTOFF, SALT_BRIDGE_CUTOFF, atom_part_bits
from kinship.contacts.fast.roles import atom_role_bits
from kinship.contacts.fast.result_builder import build_fast_result
from kinship.contacts.fast.water import remap_frame_contacts_to_sites, water_atom_contact_ids
from kinship.core.interaction_types import InteractionType
from kinship.contacts.options import cpu_count
from kinship.contacts.trajectory_run import (
    find_density_sites,
    run_directory,
    run_frame_blocks,
    split_frames,
    worker_files,
)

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
    water_heavy = _water_atomgroup(universe, water_selection)
    if water_heavy is not None and not options.clustered:
        inspect_water_trajectory(universe, water_heavy, step=options.stride)

    with run_directory(options) as run_dir:
        cluster_centers_dict = {}
        aligned_trajectory = None
        score_universe = universe
        if options.clustered:
            sites = find_density_sites(
                universe, options, run_dir, topology or source_file, region_waters
            )
            cluster_centers_dict = sites.centers
            aligned_trajectory = sites.aligned_trajectory
            if aligned_trajectory:
                # The aligned trajectory holds only the strided frames.
                frame_indices = list(range(trajectory_length))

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
        files = worker_files(universe, topology_path, trajectory_path, n_jobs, trajectory_length)
        use_parallel = files is not None
        if aligned_trajectory:
            score_universe = Universe(topology_path, aligned_trajectory)
            install_ligand_chemistry(score_universe, ligand_chemistry)

        print(
            f"Analyzing contacts across {trajectory_length} frames"
            + (f" with {n_jobs} processes..." if n_jobs != 1 else "..."),
        )
        logger.info("Running H-bond analysis on trajectory...")
        if not hbond_selection:
            hbond_selection = (
                water_region_selection(options.water_names, options.water_shell_radius, ligand_selection)
                if options.include_waters
                else solute_selection(ligand_selection)
            )
        hbond_map, hbond_frames = map_hbonds(
            score_universe,
            hbond_selection,
            1 if aligned_trajectory else options.stride,
            n_jobs if use_parallel else 1,
            topology=topology_path,
            trajectory=trajectory_path,
            water_names=options.water_names if options.include_waters else None,
            with_frames=True,
            **_hbond_criteria(analyzer),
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
            metal_detector=analyzer.detectors.get(InteractionType.METAL),
            halogen_detector=analyzer.detectors.get(InteractionType.HALOGEN_BOND),
            metal_ligands=frozenset(
                resid for resid, chemistry in ligands_by_resid.items() if chemistry.metal_atoms
            ),
            halogen_ligands=frozenset(
                resid for resid, chemistry in ligands_by_resid.items() if chemistry.halogen_donors
            ),
            cluster_centers=cluster_centers_dict,
            hbond_pairs=frozenset(hbond_map.keys()),
            role_cutoffs=(
                _detector_cutoff(analyzer, InteractionType.HYDROPHOBIC, HYDROPHOBIC_CUTOFF),
                _detector_cutoff(analyzer, InteractionType.SALT_BRIDGE, SALT_BRIDGE_CUTOFF),
            ),
            water_selection=water_selection,
            ligand_selection=ligand_selection,
            ligand_chemistry=ligand_chemistry,
            run_dir=run_dir,
        )
        # One block per worker: each block writes its own hit log.
        chunk_results = run_frame_blocks(
            score_universe,
            files,
            split_frames(frame_indices, cpu_count(n_jobs) if use_parallel else 1),
            n_jobs,
            _score_frame_block,
            config,
            stage="Scoring contacts",
            status_dir=run_dir,
        )

        traces = merge_traces(chunk["traces"] for chunk in chunk_results)
        load_kept_scores(
            [chunk["hit_log"] for chunk in chunk_results],
            traces,
            trajectory_length,
            min_mean_score=options.min_mean_score,
        )
        clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}
        clustered_hbond_pairs: Set[Tuple[int, int]] = set()
        clustered_metal_pairs: Set[Tuple[int, int]] = set()
        for chunk in chunk_results:
            for pair, waters in chunk["contributing_waters"].items():
                clustered_pair_to_water_resids.setdefault(pair, set()).update(waters)
            clustered_hbond_pairs.update(chunk["clustered_hbond_pairs"])
            clustered_metal_pairs.update(chunk["clustered_metal_pairs"])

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
            hbond_frames=hbond_frames,
            all_contact_scores=traces[KIND_CONTACT],
            clustered_contact_scores=traces[KIND_CLUSTERED],
            clustered_pair_to_water_resids=clustered_pair_to_water_resids,
            clustered_hbond_pairs=clustered_hbond_pairs,
            clustered_metal_pairs=clustered_metal_pairs,
            cluster_centers_dict=cluster_centers_dict,
            pipi_detections=traces[KIND_PIPI],
            catpi_detections=traces[KIND_CATPI],
            metal_detections=traces[KIND_METAL],
            halogen_detections=traces[KIND_HALOGEN],
            n_jobs=n_jobs,
            ligand_chemistry=ligands_by_resid,
            water_contacts_only=options.water_contacts_only and options.include_waters,
            min_mean_score=options.min_mean_score,
            ignore_vdw_in_label=options.ignore_vdw_in_label,
        )
    return result


def _hbond_criteria(analyzer) -> dict:
    """Donor-acceptor cutoff and minimum D-H-A angle of the analyzer's H-bond detector."""
    detector = analyzer.detectors.get(InteractionType.HBOND)
    if detector is None:
        return {}
    return {
        "d_a_cutoff": float(detector.cutoff),
        "angle_cutoff": float(detector.angle_ideal - detector.angle_tolerance),
    }


def _detector_cutoff(analyzer, interaction_type, default: float) -> float:
    detector = analyzer.detectors.get(interaction_type)
    return float(getattr(detector, "cutoff", default)) if detector is not None else default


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


def _score_frame_block(universe, frame_indices, first_position: int, config: FastConfig):
    """Score one block of frames on ``universe`` (this process's, or a worker's)."""
    options = config.options
    install_ligand_chemistry(universe, config.ligand_chemistry)
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(options.first_res, config.biggest_res, config.ligand_selection)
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
    clustered_metal_pairs = set()
    solute_resids = protein_heavy.resids
    sequence_resids = universe.select_atoms(protein_selection()).resids
    # Waters have contact IDs above WATER_CONTACT_ID_BASE, so they are never solute IDs.
    solute_ids = {int(resid) for resid in np.asarray(solute_resids).ravel()}
    frame_scores = {}
    frame_minima = {}
    frame_parts = {}
    frame_flags = {}
    frame_type_parts = {}
    ligand_resids = sorted({int(resid) for resid, _ in config.ligand_chemistry})
    solute_parts = atom_part_bits(protein_heavy, ligand_resids)
    ligands_by_resid = {int(resid): chemistry for (resid, _), chemistry in config.ligand_chemistry.items()}
    solute_roles = atom_role_bits(protein_heavy, ligands_by_resid)

    for local_index, trajectory_index in enumerate(frame_indices):
        universe.trajectory[trajectory_index]
        if options.include_waters:
            water_positions = water_heavy.positions
            abort_if_too_many_waters(water_molecule_count(water_heavy))
            positions = np.vstack((protein_heavy.positions, water_positions))
            atom_resids = np.concatenate((protein_heavy.resids, water_atom_contact_ids(water_heavy)))
            atom_parts = np.concatenate((solute_parts, atom_part_bits(water_heavy)))
            # Waters are neither hydrophobic nor charged.
            atom_roles = np.concatenate((solute_roles, np.zeros(len(water_positions), dtype=np.int64)))
            water_contact_ids = water_atom_contact_ids(water_heavy)
        else:
            water_positions = None
            positions = protein_heavy.positions
            atom_resids = protein_heavy.resids
            atom_parts = solute_parts
            atom_roles = solute_roles
            water_contact_ids = None

        score_frame_pairs(
            positions=positions,
            atom_resids=atom_resids,
            protein_resids=sequence_resids,
            min_sequence_separation=config.min_sequence_separation,
            scorer=config.scorer,
            frame_scores=frame_scores,
            frame_minima=frame_minima,
            frame_parts=frame_parts,
            atom_parts=atom_parts,
            frame_flags=frame_flags,
            atom_roles=atom_roles,
            role_cutoffs=config.role_cutoffs,
            frame_type_parts=frame_type_parts,
        )
        hits = FrameHits()
        detect_frame_geometry(
            universe=universe,
            pipi_candidates=config.pipi_candidate_pairs,
            pipi_detector=config.pipi_detector,
            catpi_candidates=config.catpi_candidate_pairs,
            catpi_detector=config.catpi_detector,
            hits=hits,
            frame_minima=frame_minima,
            metal_ligands=config.metal_ligands,
            metal_detector=config.metal_detector,
            halogen_ligands=config.halogen_ligands,
            halogen_detector=config.halogen_detector,
        )
        if options.clustered:
            remap_frame_contacts_to_sites(
                water_positions=water_positions,
                water_resids=water_contact_ids,
                site_centers=config.cluster_centers,
                cutoff=options.site_cutoff,
                frame_scores=frame_scores,
                frame_distances=frame_minima,
                frame_parts=frame_parts,
                hits=hits,
                contributing_waters=contributing_waters,
                hbond_pairs=config.hbond_pairs,
                clustered_hbond_pairs=clustered_hbond_pairs,
                metal_pairs=hits.by_kind[KIND_METAL],
                clustered_metal_pairs=clustered_metal_pairs,
            )
            kept_scores = {
                pair: score
                for pair, score in frame_scores.items()
                if pair[0] in solute_ids and pair[1] in solute_ids
            }
        else:
            kept_scores = frame_scores
        for pair, score in kept_scores.items():
            hits.add(
                KIND_CONTACT,
                pair,
                score,
                frame_minima.get(pair),
                frame_parts.get(pair),
                frame_flags.get(pair, 0),
                frame_type_parts.get(pair),
            )
        recorder.record(first_position + local_index, hits)
        if (local_index + 1) % 100 == 0:
            print(
                f"  Processed {local_index + 1}/{n_local} frames...",
            )

    recorder.close()
    return {
        "protein_resids": solute_resids,
        "traces": recorder.traces,
        "contributing_waters": contributing_waters,
        "clustered_hbond_pairs": clustered_hbond_pairs,
        "clustered_metal_pairs": clustered_metal_pairs,
        "hit_log": recorder.path,
    }
