"""Per-frame residue indexing, scoring, and geometric detector checks."""

import numpy as np

from kinship.contacts.constants import (
    AROMATIC_RESIDUES,
    CATIONIC_RESIDUES,
)
from kinship.contacts.fast.scoring import pack_residue_ranges, score_packed_pairs


def build_residue_context(
    universe, protein_heavy, first_res, last_res, min_sequence_separation
):
    """Build residue atom ranges and geometry-detector candidate pairs."""
    residue_names = {
        residue.resid: residue.resname.upper() for residue in universe.residues
    }
    protein_resids = protein_heavy.resids
    residue_ranges = {}
    for residue_id in range(first_res, last_res + 1):
        atom_indices = np.where(protein_resids == residue_id)[0]
        if len(atom_indices):
            residue_ranges[residue_id] = atom_indices

    aromatic = {
        residue_id
        for residue_id, name in residue_names.items()
        if first_res <= residue_id <= last_res
        and name.upper() in AROMATIC_RESIDUES
    }
    cationic = {
        residue_id
        for residue_id, name in residue_names.items()
        if first_res <= residue_id <= last_res
        and name.upper() in CATIONIC_RESIDUES
    }
    pipi_pairs = {
        (first, second)
        for first in aromatic
        for second in aromatic
        if second > first
        and abs(second - first) >= min_sequence_separation
    }
    catpi_pairs = {
        tuple(sorted((cation, aromatic_residue)))
        for cation in cationic
        for aromatic_residue in aromatic
        if abs(aromatic_residue - cation) >= min_sequence_separation
    }
    return (
        residue_names,
        residue_ranges,
        aromatic,
        cationic,
        pipi_pairs,
        catpi_pairs,
    )


def score_frame_pairs(
    *,
    residue_ids,
    residue_ranges,
    distances,
    protein_resids,
    frame_index,
    min_sequence_separation,
    scorer,
    zero_trajectory,
    contact_scores,
    contact_min_distances,
):
    """Update trajectory arrays with all distance-based contacts in one frame."""
    packed = pack_residue_ranges(residue_ids, residue_ranges, protein_resids)
    pair_first, pair_second, pair_scores, pair_minima = score_packed_pairs(
        distances,
        packed,
        min_sequence_separation,
        scorer,
    )
    for index in range(pair_first.shape[0]):
        pair = (int(pair_first[index]), int(pair_second[index]))
        if pair not in contact_scores:
            contact_scores[pair] = zero_trajectory.copy()
            contact_min_distances[pair] = zero_trajectory.copy()
        contact_scores[pair][frame_index] = float(pair_scores[index])
        contact_min_distances[pair][frame_index] = float(pair_minima[index])


def detect_frame_geometry(
    *,
    universe,
    frame_index,
    zero_trajectory,
    pipi_candidates,
    pipi_detector,
    catpi_candidates,
    catpi_detector,
    pipi_detections,
    catpi_detections,
):
    """Update binary pi-pi and cation-pi trajectories for one frame."""
    if pipi_detector:
        for pair in pipi_candidates:
            if pipi_detector.detect(*pair, universe):
                pipi_detections.setdefault(pair, zero_trajectory.copy())[
                    frame_index
                ] = 1.0
    if catpi_detector:
        for pair in catpi_candidates:
            if catpi_detector.detect(*pair, universe):
                catpi_detections.setdefault(pair, zero_trajectory.copy())[
                    frame_index
                ] = 1.0
