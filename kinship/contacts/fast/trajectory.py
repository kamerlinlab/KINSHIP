"""Fast vectorized trajectory orchestration."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array
from MDAnalysis.coordinates.memory import MemoryReader

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.fast.frame_geometry import (
    build_residue_context,
    detect_frame_geometry,
    score_frame_pairs,
)
from kinship.contacts.fast.result_builder import build_fast_result
from kinship.contacts.fast.water import (
    build_individual_water_ranges,
    remap_frame_contacts_to_sites,
)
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
    solvate_protein: bool = True,
    solvate_radius: float = 8.0,
    water_names: dict = None,
    n_jobs: int = 1,
    topology: Optional[str] = None,
    trajectory_file: Optional[str] = None,
) -> ContactResult:
    """
    Fast vectorized trajectory analysis (KIF-style).

    This method is much faster than the detailed method because:
    1. H-bond analysis is run once upfront for the entire trajectory
    2. Heavy atom distances are calculated vectorized per frame
    3. Contact scoring uses the PyContact sigmoid function
    4. Pi-pi and cation-pi are detected only for relevant residue pairs

    Interaction types detected: salt bridge, hbond, hydrophobic, pi-pi, cation-pi, vdw.

    Frame scoring can be parallelized with joblib when n_jobs != 1 and the
    topology/trajectory live on disk.
    """
    cutoff = 1.0
    n_frames = len(universe.trajectory)
    frame_indices = list(range(0, n_frames, stride))
    trajectory_length = len(frame_indices)

    biggest_protein_res = max(universe.select_atoms("name CA").resids)
    biggest_res = min(last_res, biggest_protein_res)

    protein_heavy = universe.select_atoms(
        f"not name H* and resid {first_res}-{biggest_res}"
    )

    water_heavy = None
    if include_waters:
        if solvate_protein:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H* and sphzone {solvate_radius} protein",
                updating=True,
            )
        else:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H*"
            )

    if include_waters and water_heavy is not None and len(protein_heavy) and len(water_heavy) == 0:
        return ContactResult(
            interactions=[],
            scores=pd.DataFrame(),
            scoring_type=analyzer.scorer.name,
            source_file=source_file,
            metadata={
                "first_res": first_res,
                "last_res": last_res,
                "n_frames": 0,
                "n_jobs": n_jobs,
            },
        )

    cluster_centers_dict = {}
    if include_waters and water_mode == "clustered":
        logger.info("Computing water density sites...")
        density_result = compute_density_sites(universe, water_names)
        site_offset = int(universe.residues.resids.max()) + 1
        cluster_centers_dict = {
            site_offset + index: center
            for index, center in enumerate(density_result.centers.values())
        }
        logger.info(f"Found {len(cluster_centers_dict)} water density sites")

    (
        residue_names,
        residue_ranges,
        aromatic_residues,
        cationic_residues,
        pipi_candidate_pairs,
        catpi_candidate_pairs,
    ) = build_residue_context(
        universe,
        protein_heavy,
        first_res,
        biggest_res,
        analyzer.min_sequence_separation,
    )

    logger.info(
        f"Found {len(aromatic_residues)} aromatic residues, {len(cationic_residues)} cationic residues"
    )
    logger.info(
        f"Pi-pi candidate pairs: {len(pipi_candidate_pairs)}, Cation-pi candidate pairs: {len(catpi_candidate_pairs)}"
    )

    logger.info("Running H-bond analysis on trajectory...")
    hbond_map = analyzer._determine_hbond_pairs_fast(universe, stride)

    if include_waters:
        logger.info("Running water-region H-bond analysis...")
        water_hbond_map = analyzer._determine_water_region_hbond_pairs(
            universe,
            water_names,
            solvate_protein,
            stride=stride,
            solvate_radius=solvate_radius,
        )
        hbond_map.update(water_hbond_map)

    hbond_pairs = set(hbond_map.keys())
    logger.info(f"Found {len(hbond_pairs)} H-bond pairs")

    pipi_detector = analyzer.detectors.get(InteractionType.PI_PI)
    catpi_detector = analyzer.detectors.get(InteractionType.CATION_PI)

    print(f"Analyzing contacts across {trajectory_length} frames...")

    topology_path = topology or source_file
    trajectory_path = _trajectory_filename(universe, trajectory_file)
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

    chunk_kwargs = dict(
        first_res=first_res,
        biggest_res=biggest_res,
        include_waters=include_waters,
        water_mode=water_mode,
        solvate_protein=solvate_protein,
        solvate_radius=solvate_radius,
        water_names=water_names,
        residue_ranges=residue_ranges,
        min_sequence_separation=analyzer.min_sequence_separation,
        scorer=analyzer.scorer,
        pipi_candidate_pairs=list(pipi_candidate_pairs),
        catpi_candidate_pairs=list(catpi_candidate_pairs),
        pipi_detector=pipi_detector,
        catpi_detector=catpi_detector,
        cluster_centers_dict=cluster_centers_dict,
        hbond_pairs=hbond_pairs,
        cutoff=cutoff,
    )

    if use_parallel:
        logger.info(
            "Fast trajectory analysis using %s process(es) over %s frames",
            n_jobs,
            trajectory_length,
        )
        chunk_results = _score_frames_parallel(
            topology_path,
            trajectory_path,
            frame_indices,
            n_jobs,
            chunk_kwargs,
        )
    else:
        chunk_results = [
            _score_frame_chunk(
                universe,
                protein_heavy,
                water_heavy,
                frame_indices,
                **chunk_kwargs,
            )
        ]

    all_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
    all_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}
    pipi_detections: Dict[Tuple[int, int], np.ndarray] = {}
    catpi_detections: Dict[Tuple[int, int], np.ndarray] = {}
    clustered_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
    clustered_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}
    clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}
    clustered_hbond_pairs: Set[Tuple[int, int]] = set()
    protein_resids = protein_heavy.resids
    offset = 0
    for chunk in chunk_results:
        protein_resids = chunk["protein_resids"]
        _merge_pair_arrays(
            all_contact_scores, chunk["contact_scores"], offset, trajectory_length
        )
        _merge_pair_arrays(
            all_contact_min_dists, chunk["contact_min_dists"], offset, trajectory_length
        )
        _merge_pair_arrays(pipi_detections, chunk["pipi"], offset, trajectory_length)
        _merge_pair_arrays(catpi_detections, chunk["catpi"], offset, trajectory_length)
        _merge_pair_arrays(
            clustered_contact_scores,
            chunk["clustered_scores"],
            offset,
            trajectory_length,
        )
        _merge_pair_arrays(
            clustered_contact_min_dists,
            chunk["clustered_dists"],
            offset,
            trajectory_length,
        )
        for pair, waters in chunk["contributing_waters"].items():
            clustered_pair_to_water_resids.setdefault(pair, set()).update(waters)
        clustered_hbond_pairs.update(chunk["clustered_hbond_pairs"])
        offset += chunk["n_frames"]

    return build_fast_result(
        analyzer=analyzer,
        universe=universe,
        source_file=source_file,
        first_res=first_res,
        last_res=last_res,
        n_frames=n_frames,
        stride=stride,
        trajectory_length=trajectory_length,
        include_waters=include_waters,
        water_mode=water_mode,
        residue_names=residue_names,
        protein_resids=protein_resids,
        hbond_map=hbond_map,
        all_contact_scores=all_contact_scores,
        all_contact_min_dists=all_contact_min_dists,
        clustered_contact_scores=clustered_contact_scores,
        clustered_contact_min_dists=clustered_contact_min_dists,
        clustered_pair_to_water_resids=clustered_pair_to_water_resids,
        clustered_hbond_pairs=clustered_hbond_pairs,
        cluster_centers_dict=cluster_centers_dict,
        pipi_detections=pipi_detections,
        catpi_detections=catpi_detections,
        n_jobs=n_jobs,
    )


def _trajectory_filename(universe: Universe, trajectory_file: Optional[str]) -> Optional[str]:
    path = trajectory_file or getattr(universe.trajectory, "filename", None)
    if isinstance(path, (list, tuple)):
        path = path[0] if path else None
    if isinstance(path, bytes):
        path = path.decode()
    return path


def _can_parallelize(universe: Universe, topology: Optional[str], trajectory_file: Optional[str]) -> bool:
    if not topology or not trajectory_file:
        return False
    if isinstance(universe.trajectory, MemoryReader):
        return False
    return True


def _split_chunks(items: List[int], n_jobs: int) -> List[List[int]]:
    n_items = len(items)
    if n_jobs < 0:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, min(int(n_jobs), n_items))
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


def _merge_pair_arrays(dest: dict, source: dict, offset: int, full_length: int) -> None:
    for pair, values in source.items():
        if pair not in dest:
            dest[pair] = np.zeros(full_length)
        dest[pair][offset:offset + len(values)] = values


def _score_frames_parallel(topology, trajectory_file, frame_indices, n_jobs, chunk_kwargs):
    from joblib import Parallel, delayed

    chunks = _split_chunks(frame_indices, n_jobs)
    return Parallel(n_jobs=n_jobs)(
        delayed(_score_frames_worker)(topology, trajectory_file, chunk, chunk_kwargs)
        for chunk in chunks
    )


def _score_frames_worker(topology, trajectory_file, frame_indices, chunk_kwargs):
    universe = Universe(topology, trajectory_file)
    first_res = chunk_kwargs["first_res"]
    biggest_res = chunk_kwargs["biggest_res"]
    protein_heavy = universe.select_atoms(
        f"not name H* and resid {first_res}-{biggest_res}"
    )
    water_heavy = None
    if chunk_kwargs["include_waters"]:
        water_names = chunk_kwargs["water_names"]
        if chunk_kwargs["solvate_protein"]:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H* and sphzone {chunk_kwargs['solvate_radius']} protein",
                updating=True,
            )
        else:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H*"
            )
    return _score_frame_chunk(
        universe,
        protein_heavy,
        water_heavy,
        frame_indices,
        **chunk_kwargs,
    )


def _score_frame_chunk(
    universe,
    protein_heavy,
    water_heavy,
    frame_indices,
    *,
    first_res,
    biggest_res,
    include_waters,
    water_mode,
    solvate_protein,
    solvate_radius,
    water_names,
    residue_ranges,
    min_sequence_separation,
    scorer,
    pipi_candidate_pairs,
    catpi_candidate_pairs,
    pipi_detector,
    catpi_detector,
    cluster_centers_dict,
    hbond_pairs,
    cutoff,
):
    del first_res, biggest_res, solvate_protein, solvate_radius, water_names
    n_local = len(frame_indices)
    zeros = np.zeros(n_local)
    contact_scores = {}
    contact_min_dists = {}
    pipi_detections = {}
    catpi_detections = {}
    clustered_scores = {}
    clustered_dists = {}
    contributing_waters = {}
    clustered_hbond_pairs = set()
    protein_resids = protein_heavy.resids

    for local_index, trajectory_index in enumerate(frame_indices):
        universe.trajectory[trajectory_index]
        if include_waters:
            water_positions = water_heavy.positions
            water_resids_frame = water_heavy.resids
            protein_offset = len(protein_heavy)
            frame_residue_ranges = build_individual_water_ranges(
                residue_ranges, water_resids_frame, protein_offset
            )
            all_heavy_positions = np.vstack((protein_heavy.positions, water_positions))
            res_arr = np.unique(np.concatenate((protein_heavy.resids, water_resids_frame)))
        else:
            water_positions = None
            water_resids_frame = None
            frame_residue_ranges = residue_ranges
            all_heavy_positions = protein_heavy.positions
            res_arr = np.unique(protein_heavy.resids)

        heavy_atom_dists = distance_array(all_heavy_positions, all_heavy_positions)
        protein_resids = protein_heavy.resids
        score_frame_pairs(
            residue_ids=res_arr,
            residue_ranges=frame_residue_ranges,
            distances=heavy_atom_dists,
            protein_resids=protein_resids,
            frame_index=local_index,
            min_sequence_separation=min_sequence_separation,
            scorer=scorer,
            zero_trajectory=zeros,
            contact_scores=contact_scores,
            contact_min_distances=contact_min_dists,
        )
        detect_frame_geometry(
            universe=universe,
            frame_index=local_index,
            zero_trajectory=zeros,
            pipi_candidates=pipi_candidate_pairs,
            pipi_detector=pipi_detector,
            catpi_candidates=catpi_candidate_pairs,
            catpi_detector=catpi_detector,
            pipi_detections=pipi_detections,
            catpi_detections=catpi_detections,
        )
        if include_waters and water_mode == "clustered":
            remap_frame_contacts_to_sites(
                frame_index=local_index,
                water_positions=water_positions,
                water_resids=water_resids_frame,
                site_centers=cluster_centers_dict,
                cutoff=cutoff,
                contact_scores=contact_scores,
                contact_distances=contact_min_dists,
                clustered_scores=clustered_scores,
                clustered_distances=clustered_dists,
                contributing_waters=contributing_waters,
                hbond_pairs=hbond_pairs,
                clustered_hbond_pairs=clustered_hbond_pairs,
                zero_trajectory=zeros,
            )
        if (local_index + 1) % 100 == 0:
            print(f"  Processed {local_index + 1}/{n_local} frames...")

    return {
        "n_frames": n_local,
        "protein_resids": protein_resids,
        "contact_scores": contact_scores,
        "contact_min_dists": contact_min_dists,
        "pipi": pipi_detections,
        "catpi": catpi_detections,
        "clustered_scores": clustered_scores,
        "clustered_dists": clustered_dists,
        "contributing_waters": contributing_waters,
        "clustered_hbond_pairs": clustered_hbond_pairs,
    }
