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
from MDAnalysis.analysis.distances import distance_array
from MDAnalysis.coordinates.memory import MemoryReader

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.fast.active_region import (
    abort_if_pairwise_matrix_too_large,
    abort_if_too_many_waters,
    abort_if_water_group_too_large,
    active_region_selections,
    solute_heavy_selection,
    water_molecule_count,
)
from kinship.contacts.fast.frame_geometry import (
    build_residue_context,
    detect_frame_geometry,
    score_frame_pairs,
)
from kinship.contacts.fast.result_builder import build_fast_result
from kinship.contacts.fast.score_trace import (
    KIND_CATPI,
    KIND_CLUSTERED,
    KIND_CONTACT,
    KIND_PIPI,
    HitLog,
    ScoreTrace,
    reload_kept_hits,
)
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
    active_region_reference: Optional[str] = None,
    active_region_radius: float = 8.0,
    active_region_com: bool = False,
    active_region_only: bool = True,
    water_density_threshold: float = 1.0,
    water_density_delta: float = 0.5,
    water_density_output: Optional[str] = "water_density",
    water_model: str = "TIP3P",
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
    # Density maxima sit on a 1 Å grid, so a water can be farther than 1 Å
    # from the voxel center. This matches compute_density_sites.
    cutoff = 1.5
    n_frames = len(universe.trajectory)
    frame_indices = list(range(0, n_frames, stride))
    trajectory_length = len(frame_indices)

    biggest_protein_res = max(universe.select_atoms("name CA").resids)
    biggest_res = min(last_res, biggest_protein_res)

    protein_selection = None
    water_selection = None
    hbond_selection = None
    reference_resids: list[int] = []
    restrict_region = active_region_only and active_region_reference
    if restrict_region:
        protein_selection, water_selection, hbond_selection = active_region_selections(
            universe,
            active_region_reference,
            active_region_radius,
            use_com=active_region_com,
            water_names=water_names,
        )
        reference_resids = sorted(
            {int(resid) for resid in universe.select_atoms(active_region_reference).resids}
        )
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(
            protein_selection, first_res, biggest_res, reference_resids
        )
    )

    water_heavy = None
    if include_waters:
        if restrict_region:
            water_heavy = universe.select_atoms(water_selection, updating=True)
        elif solvate_protein:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H* and sphzone {solvate_radius} protein",
                updating=True,
            )
        else:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H*"
            )

    if include_waters and water_heavy is not None:
        abort_if_water_group_too_large(universe, water_heavy)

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
    aligned_trajectory = None
    if include_waters and water_mode == "clustered":
        logger.info("Computing water density sites...")
        oxygen_selection = None
        if water_selection:
            oxygen_selection = f"({water_selection}) and name O*"
        site_offset = int(universe.residues.resids.max()) + 1
        density_result = compute_density_sites(
            universe,
            water_names,
            water_selection=oxygen_selection,
            threshold=water_density_threshold,
            delta=water_density_delta,
            output_path=water_density_output,
            site_id_offset=site_offset,
            water_model=water_model,
            retain_observations=False,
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
            float(density_meta.get("threshold", water_density_threshold)),
        )
        if density_meta.get("density_dx"):
            logger.info(
                "Wrote water density grid to %s and hotspots to %s",
                density_meta["density_dx"],
                density_meta["density_sites"],
            )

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
    if hbond_selection:
        from kinship.contacts.fast.hbonds import _map_hbonds

        hbond_map = _map_hbonds(universe, hbond_selection, stride, n_jobs)
    else:
        hbond_map = analyzer._determine_hbond_pairs_fast(universe, stride, n_jobs=n_jobs)
        if include_waters:
            logger.info("Running water-region H-bond analysis...")
            water_hbond_map = analyzer._determine_water_region_hbond_pairs(
                universe,
                water_names,
                solvate_protein,
                stride=stride,
                solvate_radius=solvate_radius,
                n_jobs=n_jobs,
            )
            hbond_map.update(water_hbond_map)

    hbond_pairs = set(hbond_map.keys())
    logger.info(f"Found {len(hbond_pairs)} H-bond pairs")

    pipi_detector = analyzer.detectors.get(InteractionType.PI_PI)
    catpi_detector = analyzer.detectors.get(InteractionType.CATION_PI)

    print(
        f"Analyzing contacts across {trajectory_length} frames"
        + (f" with {n_jobs} processes..." if n_jobs != 1 else "...")
    )

    topology_path = topology or source_file
    trajectory_path = aligned_trajectory or _trajectory_filename(universe, trajectory_file)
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

    spill_dir = tempfile.mkdtemp(prefix="kinship-hits-", dir=os.getcwd())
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
        protein_selection=protein_selection,
        water_selection=water_selection,
        reference_resids=reference_resids,
        spill_dir=spill_dir,
    )

    n_heavy = len(protein_heavy) + (len(water_heavy) if water_heavy is not None else 0)
    abort_if_pairwise_matrix_too_large(n_heavy, n_jobs=n_jobs if use_parallel else 1)

    try:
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

        all_contact_scores: Dict[Tuple[int, int], ScoreTrace] = {}
        pipi_detections: Dict[Tuple[int, int], ScoreTrace] = {}
        catpi_detections: Dict[Tuple[int, int], ScoreTrace] = {}
        clustered_contact_scores: Dict[Tuple[int, int], ScoreTrace] = {}
        clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}
        clustered_hbond_pairs: Set[Tuple[int, int]] = set()
        protein_resids = protein_heavy.resids
        offset = 0
        for chunk in chunk_results:
            protein_resids = chunk["protein_resids"]
            _merge_traces(all_contact_scores, chunk["contact_scores"], offset)
            _merge_traces(pipi_detections, chunk["pipi"], offset)
            _merge_traces(catpi_detections, chunk["catpi"], offset)
            _merge_traces(clustered_contact_scores, chunk["clustered_scores"], offset)
            reload_kept_hits(chunk["hit_log"], all_contact_scores, KIND_CONTACT, offset, trajectory_length)
            reload_kept_hits(chunk["hit_log"], pipi_detections, KIND_PIPI, offset, trajectory_length)
            reload_kept_hits(chunk["hit_log"], catpi_detections, KIND_CATPI, offset, trajectory_length)
            reload_kept_hits(
                chunk["hit_log"], clustered_contact_scores, KIND_CLUSTERED, offset, trajectory_length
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
            clustered_contact_scores=clustered_contact_scores,
            clustered_pair_to_water_resids=clustered_pair_to_water_resids,
            clustered_hbond_pairs=clustered_hbond_pairs,
            cluster_centers_dict=cluster_centers_dict,
            pipi_detections=pipi_detections,
            catpi_detections=catpi_detections,
            n_jobs=n_jobs,
        )
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)
        if aligned_trajectory and os.path.abspath(str(aligned_trajectory)) != os.path.abspath(
            str(trajectory_file or "")
        ):
            try:
                os.remove(aligned_trajectory)
            except OSError:
                pass
        from kinship.contacts.fast.parallel import reap_worker_processes

        reap_worker_processes()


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


def _spill_dirty(log: HitLog, kind: int, traces: dict, pairs: list) -> None:
    for pair in pairs:
        trace = traces.get(pair)
        if trace is None or not trace.dirty:
            continue
        frames, values = trace.drain()
        for frame, value in zip(frames, values):
            log.write(kind, pair[0], pair[1], frame, value)


def _merge_traces(dest: dict, source: dict, offset: int) -> None:
    for pair, trace in source.items():
        dest.setdefault(pair, ScoreTrace()).merge(trace, offset)


def _score_frames_parallel(topology, trajectory_file, frame_indices, n_jobs, chunk_kwargs):
    from kinship.contacts.fast.parallel import run_parallel

    chunks = _split_chunks(frame_indices, n_jobs)
    return run_parallel(
        [
            (_score_frames_worker, (topology, trajectory_file, chunk, chunk_kwargs))
            for chunk in chunks
        ],
        n_jobs,
    )


def _score_frames_worker(topology, trajectory_file, frame_indices, chunk_kwargs):
    universe = Universe(topology, trajectory_file)
    first_res = chunk_kwargs["first_res"]
    biggest_res = chunk_kwargs["biggest_res"]
    protein_heavy = universe.select_atoms(
        solute_heavy_selection(
            chunk_kwargs.get("protein_selection"),
            first_res,
            biggest_res,
            chunk_kwargs.get("reference_resids") or (),
        )
    )
    water_heavy = None
    if chunk_kwargs["include_waters"]:
        water_names = chunk_kwargs["water_names"]
        if chunk_kwargs.get("water_selection"):
            water_heavy = universe.select_atoms(chunk_kwargs["water_selection"], updating=True)
        elif chunk_kwargs["solvate_protein"]:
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
    protein_selection=None,
    water_selection=None,
    reference_resids=None,
    spill_dir=None,
):
    del protein_selection, water_selection, reference_resids
    del first_res, biggest_res, solvate_protein, solvate_radius, water_names
    n_local = len(frame_indices)
    log_name = f"hits-{frame_indices[0] if frame_indices else 0}.bin"
    hit_log = HitLog(os.path.join(spill_dir or tempfile.gettempdir(), log_name))
    contact_scores = {}
    pipi_detections = {}
    catpi_detections = {}
    clustered_scores = {}
    contributing_waters = {}
    clustered_hbond_pairs = set()
    solute_resids = protein_heavy.resids
    sequence_resids = universe.select_atoms("protein").resids
    sequence_ids = {int(resid) for resid in np.asarray(sequence_resids).ravel()}
    frame_scores = {}
    frame_minima = {}

    for local_index, trajectory_index in enumerate(frame_indices):
        universe.trajectory[trajectory_index]
        if include_waters:
            water_positions = water_heavy.positions
            water_resids_frame = water_heavy.resids
            abort_if_too_many_waters(water_molecule_count(water_heavy))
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

        abort_if_pairwise_matrix_too_large(len(all_heavy_positions), n_jobs=1)
        heavy_atom_dists = distance_array(all_heavy_positions, all_heavy_positions)
        score_frame_pairs(
            residue_ids=res_arr,
            residue_ranges=frame_residue_ranges,
            distances=heavy_atom_dists,
            protein_resids=sequence_resids,
            min_sequence_separation=min_sequence_separation,
            scorer=scorer,
            frame_scores=frame_scores,
            frame_minima=frame_minima,
        )
        pipi_touched = []
        catpi_touched = []
        detect_frame_geometry(
            universe=universe,
            frame_index=local_index,
            pipi_candidates=pipi_candidate_pairs,
            pipi_detector=pipi_detector,
            catpi_candidates=catpi_candidate_pairs,
            catpi_detector=catpi_detector,
            pipi_detections=pipi_detections,
            catpi_detections=catpi_detections,
            pipi_touched=pipi_touched,
            catpi_touched=catpi_touched,
        )
        clustered_touched = []
        if include_waters and water_mode == "clustered":
            remap_frame_contacts_to_sites(
                frame_index=local_index,
                water_positions=water_positions,
                water_resids=water_resids_frame,
                site_centers=cluster_centers_dict,
                cutoff=cutoff,
                frame_scores=frame_scores,
                frame_distances=frame_minima,
                clustered_scores=clustered_scores,
                contributing_waters=contributing_waters,
                hbond_pairs=hbond_pairs,
                clustered_hbond_pairs=clustered_hbond_pairs,
                touched=clustered_touched,
            )
            # Protein–protein pairs stay on the residue table. Ligand–water
            # pairs are kept only after they have been remapped onto sites,
            # so a ligand does not keep a second set of geometric contacts.
            kept_scores = {
                pair: score
                for pair, score in frame_scores.items()
                if pair[0] in sequence_ids and pair[1] in sequence_ids
            }
        else:
            kept_scores = frame_scores
        contact_touched = []
        for pair, score in kept_scores.items():
            contact_scores.setdefault(pair, ScoreTrace()).add(
                local_index, score, frame_minima.get(pair)
            )
            contact_touched.append(pair)
        _spill_dirty(hit_log, KIND_CONTACT, contact_scores, contact_touched)
        _spill_dirty(hit_log, KIND_PIPI, pipi_detections, pipi_touched)
        _spill_dirty(hit_log, KIND_CATPI, catpi_detections, catpi_touched)
        _spill_dirty(hit_log, KIND_CLUSTERED, clustered_scores, clustered_touched)
        del heavy_atom_dists
        if (local_index + 1) % 100 == 0:
            print(f"  Processed {local_index + 1}/{n_local} frames...")

    hit_log.close()
    return {
        "n_frames": n_local,
        "protein_resids": solute_resids,
        "contact_scores": contact_scores,
        "pipi": pipi_detections,
        "catpi": catpi_detections,
        "clustered_scores": clustered_scores,
        "contributing_waters": contributing_waters,
        "clustered_hbond_pairs": clustered_hbond_pairs,
        "hit_log": hit_log.path,
    }
