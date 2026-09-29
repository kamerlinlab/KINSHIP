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
        int(residue.resid): str(residue.resname) for residue in universe.residues
    }
    protein_resids = protein_heavy.resids
    residue_ranges = {}
    # Include every solute in the atom group, not only first_res–last_res.
    # A ligand numbered past the last protein residue is otherwise unscored,
    # so its waters never become WCL sites.
    for residue_id in {int(resid) for resid in np.asarray(protein_resids).ravel()}:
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
    min_sequence_separation,
    scorer,
    frame_scores,
    frame_minima,
):
    """Record this frame's distance-based contacts without storing other frames."""
    packed = pack_residue_ranges(residue_ids, residue_ranges, protein_resids)
    pair_first, pair_second, pair_scores, pair_minima = score_packed_pairs(
        distances,
        packed,
        min_sequence_separation,
        scorer,
    )
    frame_scores.clear()
    frame_minima.clear()
    for index in range(pair_first.shape[0]):
        pair = (int(pair_first[index]), int(pair_second[index]))
        frame_scores[pair] = float(pair_scores[index])
        frame_minima[pair] = float(pair_minima[index])


def detect_frame_geometry(
    *,
    universe,
    frame_index,
    pipi_candidates,
    pipi_detector,
    catpi_candidates,
    catpi_detector,
    pipi_detections,
    catpi_detections,
    pipi_touched=None,
    catpi_touched=None,
):
    """Record pi-pi and cation-pi hits without a value for every frame."""
    from kinship.contacts.fast.score_trace import ScoreTrace

    if pipi_detector:
        for pair in pipi_candidates:
            if pipi_detector.detect(*pair, universe):
                pipi_detections.setdefault(pair, ScoreTrace()).add(frame_index, 1.0)
                if pipi_touched is not None:
                    pipi_touched.append(pair)
    if catpi_detector:
        for pair in catpi_candidates:
            if catpi_detector.detect(*pair, universe):
                catpi_detections.setdefault(pair, ScoreTrace()).add(frame_index, 1.0)
                if catpi_touched is not None:
                    catpi_touched.append(pair)
