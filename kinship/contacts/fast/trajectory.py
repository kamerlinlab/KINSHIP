"""Fast vectorized trajectory orchestration."""

import logging
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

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
from kinship.watcon import watcon_clustering

logger = logging.getLogger(__name__)


def analyze_trajectory_fast(
    analyzer,
    universe: Universe,
    first_res: int,
    last_res: int,
    source_file: str,
    stride: int = 1,
    include_waters: bool = False,
    water_mode: str = 'individual',
    solvate_protein: bool = True,
    solvate_radius: float = 8.0,
    water_names: dict = None
) -> ContactResult:
    """
    Fast vectorized trajectory analysis (KIF-style).

    This method is much faster than the detailed method because:
    1. H-bond analysis is run once upfront for the entire trajectory
    2. Heavy atom distances are calculated vectorized per frame
    3. Contact scoring uses the PyContact sigmoid function
    4. Pi-pi and cation-pi are detected only for relevant residue pairs

    Interaction types detected: salt bridge, hbond, hydrophobic, pi-pi, cation-pi, vdw.

    We can/should parallelize using joblib


    """
    cutoff = 1.0
    n_frames = len(universe.trajectory)
    trajectory_length = (n_frames + stride - 1) // stride


     # Get the maximum residue in the protein
    biggest_protein_res = max(universe.select_atoms("name CA").resids)
    biggest_res = min(last_res, biggest_protein_res)

    # I don't understand why we are doing this instead of using the given last_res
    protein_heavy = universe.select_atoms(f"not name H* and resid {first_res}-{biggest_res}")

    water_heavy = None
    if include_waters:
        if solvate_protein:
            water_heavy = universe.select_atoms(
                f"resname {' '.join([f for f in water_names])} and not name H* and sphzone {solvate_radius} protein",
                updating=True
            )
        else:
            water_heavy = universe.select_atoms(f"resname {' '.join([f for f in water_names])} and not name H*")

    # No qualifying atoms
    if include_waters and water_heavy is not None and len(protein_heavy) and len(water_heavy) == 0:
        return ContactResult(
            interactions=[],
            scores=pd.DataFrame(),
            scoring_type=analyzer.scorer.name,
            source_file=source_file,
            metadata={"first_res": first_res, "last_res": last_res, "n_frames": 0},
        )

    if include_waters and water_mode == "clustered":
        logger.info("Computing water density sites...")
        hotspot_coords, density_values, cluster_centers_dict = watcon_clustering.compute_water_density_sites(universe, source_file, water_names)
        # Virtual site IDs must not collide with real residue IDs.
        site_offset = int(universe.residues.resids.max()) + 1
        cluster_centers_dict = {
            site_offset + index: center
            for index, center in enumerate(cluster_centers_dict.values())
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

    logger.info(f"Found {len(aromatic_residues)} aromatic residues, {len(cationic_residues)} cationic residues")
    logger.info(f"Pi-pi candidate pairs: {len(pipi_candidate_pairs)}, Cation-pi candidate pairs: {len(catpi_candidate_pairs)}")

    # Run H-bond analysis upfront for entire trajectory
    logger.info("Running H-bond analysis on trajectory...")
    hbond_map = analyzer._determine_hbond_pairs_fast(universe, stride)


    # Optionally, include waters. This maybe should be combined into _determine_hbond_pairs_fast, but keeping separate for now
    if include_waters:
        logger.info("Running water-region H-bond analysis...")
        water_hbond_map = analyzer._determine_water_region_hbond_pairs(
            universe, water_names, solvate_protein, stride=stride, solvate_radius=solvate_radius
        )
        # Merge water-involving H-bonds into main set
        hbond_map.update(water_hbond_map)

    hbond_pairs = hbond_map.keys()
    logger.info(f"Found {len(hbond_pairs)} H-bond pairs")

    # Initialize pi-pi and cation-pi detectors
    pipi_detector = analyzer.detectors.get(InteractionType.PI_PI)
    catpi_detector = analyzer.detectors.get(InteractionType.CATION_PI)

    # Storage for pi-pi and cation-pi detections (binary per frame)
    pipi_detections: Dict[Tuple[int, int], np.ndarray] = {}
    catpi_detections: Dict[Tuple[int, int], np.ndarray] = {}

    # Process each frame
    print(f"Analyzing contacts across {trajectory_length} frames...")
    all_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
    all_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}  


    # Clustered water storage — populated per frame from individual water contacts
    clustered_contact_scores: Dict[Tuple[int, int], np.ndarray] = {}
    clustered_contact_min_dists: Dict[Tuple[int, int], np.ndarray] = {}
    clustered_pair_to_water_resids: Dict[Tuple[int, int], Set[int]] = {}
    clustered_hbond_pairs: Set[Tuple[int, int]] = set()

    trajectory_of_zeros = np.zeros(trajectory_length)

    #Loop through trajectory and add interactions
    frame_idx = 0
    for idx, _ in enumerate(universe.trajectory):

        if idx % stride != 0:
            continue

        if include_waters:
            water_positions = water_heavy.positions
            water_resids_frame = water_heavy.resids
            protein_offset = len(protein_heavy)

            # Always use individual ranges for the core scoring
            frame_residue_ranges = build_individual_water_ranges(
                residue_ranges, water_resids_frame, protein_offset
            )
            all_heavy_positions = np.vstack((protein_heavy.positions, water_positions))
            res_arr = np.unique(np.concatenate((protein_heavy.resids, water_resids_frame)))

        else:
            frame_residue_ranges = residue_ranges
            all_heavy_positions = protein_heavy.positions
            res_arr = np.unique(protein_heavy.resids)
        # Calculate all heavy atom distances for this frame (vectorized)

        heavy_atom_dists = distance_array(
            all_heavy_positions,
            all_heavy_positions,
        )
        protein_resids = protein_heavy.resids
                   # Check all residue pairs for distance-based contacts

        score_frame_pairs(
            residue_ids=res_arr,
            residue_ranges=frame_residue_ranges,
            distances=heavy_atom_dists,
            protein_resids=protein_resids,
            frame_index=frame_idx,
            min_sequence_separation=analyzer.min_sequence_separation,
            scorer=analyzer.scorer,
            zero_trajectory=trajectory_of_zeros,
            contact_scores=all_contact_scores,
            contact_min_distances=all_contact_min_dists,
        )
        detect_frame_geometry(
            universe=universe,
            frame_index=frame_idx,
            zero_trajectory=trajectory_of_zeros,
            pipi_candidates=pipi_candidate_pairs,
            pipi_detector=pipi_detector,
            catpi_candidates=catpi_candidate_pairs,
            catpi_detector=catpi_detector,
            pipi_detections=pipi_detections,
            catpi_detections=catpi_detections,
        )

        # After scoring, remap water contacts to cluster sites for this frame
        if include_waters and water_mode == "clustered":
            remap_frame_contacts_to_sites(
                frame_index=frame_idx,
                water_positions=water_positions,
                water_resids=water_resids_frame,
                site_centers=cluster_centers_dict,
                cutoff=cutoff,
                contact_scores=all_contact_scores,
                contact_distances=all_contact_min_dists,
                clustered_scores=clustered_contact_scores,
                clustered_distances=clustered_contact_min_dists,
                contributing_waters=clustered_pair_to_water_resids,
                hbond_pairs=hbond_pairs,
                clustered_hbond_pairs=clustered_hbond_pairs,
                zero_trajectory=trajectory_of_zeros,
            )
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Processed {frame_idx}/{trajectory_length} frames...")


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
        cluster_centers_dict=(
            cluster_centers_dict
            if include_waters and water_mode == "clustered"
            else {}
        ),
        pipi_detections=pipi_detections,
        catpi_detections=catpi_detections,
    )
