"""Vectorized per-frame contact scoring."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from kinship.contacts.constants import MAX_HEAVY_DIST
from kinship.contacts.scorers import BinaryScorer, Scorer, SigmoidScorer

SCORER_BINARY = 0
SCORER_SIGMOID = 1
SCORER_GENERIC = 2

try:
    from kinship.contacts.fast._score_pairs import score_pairs as _score_pairs_cython
except ImportError:
    _score_pairs_cython = None


class PackedResidueRanges(NamedTuple):
    residue_ids: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    indices: np.ndarray
    is_protein: np.ndarray


def pack_residue_ranges(residue_ids, residue_ranges, protein_resids) -> PackedResidueRanges:
    """Pack residue atom indices into contiguous arrays for pair scoring."""
    protein_set = {int(resid) for resid in np.asarray(protein_resids).ravel()}
    ids = []
    starts = []
    ends = []
    packed = []
    is_protein = []
    for residue_id in np.asarray(residue_ids).ravel():
        residue_id = int(residue_id)
        atom_indices = residue_ranges.get(residue_id)
        if atom_indices is None:
            continue
        atom_indices = np.asarray(atom_indices, dtype=np.int64)
        if atom_indices.size == 0:
            continue
        start = len(packed)
        packed.extend(int(index) for index in atom_indices)
        ids.append(residue_id)
        starts.append(start)
        ends.append(len(packed))
        is_protein.append(1 if residue_id in protein_set else 0)
    return PackedResidueRanges(
        residue_ids=np.asarray(ids, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        indices=np.asarray(packed, dtype=np.int64),
        is_protein=np.asarray(is_protein, dtype=np.uint8),
    )


def scorer_kind(scorer: Scorer | None) -> tuple[int, float, float, float]:
    """Return (kind, cutoff, midpoint, steepness) for compiled scoring."""
    if scorer is None:
        scorer = SigmoidScorer()
    if type(scorer) is BinaryScorer:
        return SCORER_BINARY, float(scorer.cutoff), 0.0, 0.0
    if type(scorer) is SigmoidScorer:
        return (
            SCORER_SIGMOID,
            float(scorer.dist_cutoff),
            float(scorer.midpoint),
            float(scorer.steepness),
        )
    return SCORER_GENERIC, 0.0, 0.0, 0.0


def score_residue_distances(
    distances: np.ndarray,
    scorer: Scorer | None = None,
    distance_cutoff: float = 6.0,
) -> float:
    scorer = scorer or SigmoidScorer(dist_cutoff=distance_cutoff)
    return float(scorer.score_array(np.asarray(distances, dtype=float)))


def score_packed_pairs_python(
    distances: np.ndarray,
    packed: PackedResidueRanges,
    min_sequence_separation: int,
    scorer: Scorer | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unique residue-pair scoring in Python (compiler-free fallback)."""
    residue_ids = packed.residue_ids
    n_residues = residue_ids.shape[0]
    pair_first = []
    pair_second = []
    pair_scores = []
    pair_minima = []
    for first_index in range(n_residues):
        first_atoms = packed.indices[packed.starts[first_index]:packed.ends[first_index]]
        first_rows = distances[first_atoms]
        first_id = int(residue_ids[first_index])
        first_is_protein = packed.is_protein[first_index]
        for second_index in range(first_index + 1, n_residues):
            if first_is_protein and packed.is_protein[second_index]:
                if abs(int(residue_ids[second_index]) - first_id) < min_sequence_separation:
                    continue
            second_atoms = packed.indices[packed.starts[second_index]:packed.ends[second_index]]
            pair_distances = first_rows[:, second_atoms]
            minimum = float(pair_distances.min())
            if minimum > MAX_HEAVY_DIST:
                continue
            pair_first.append(first_id)
            pair_second.append(int(residue_ids[second_index]))
            pair_scores.append(score_residue_distances(pair_distances, scorer))
            pair_minima.append(minimum)
    return (
        np.asarray(pair_first, dtype=np.int64),
        np.asarray(pair_second, dtype=np.int64),
        np.asarray(pair_scores, dtype=np.float64),
        np.asarray(pair_minima, dtype=np.float64),
    )


def score_packed_pairs(
    distances: np.ndarray,
    packed: PackedResidueRanges,
    min_sequence_separation: int,
    scorer: Scorer | None,
    use_cython: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score unique residue pairs; Cython kernel when available."""
    if packed.residue_ids.size == 0:
        empty = np.empty(0, dtype=np.int64)
        empty_float = np.empty(0, dtype=np.float64)
        return empty, empty, empty_float, empty_float
    kind, cutoff, midpoint, steepness = scorer_kind(scorer)
    want_cython = (_score_pairs_cython is not None) if use_cython is None else use_cython
    if want_cython and _score_pairs_cython is not None and kind != SCORER_GENERIC:
        distances = np.ascontiguousarray(distances, dtype=np.float64)
        return _score_pairs_cython(
            distances,
            packed.residue_ids,
            packed.starts,
            packed.ends,
            packed.indices,
            packed.is_protein,
            int(min_sequence_separation),
            float(MAX_HEAVY_DIST),
            int(kind),
            cutoff,
            midpoint,
            steepness,
        )
    return score_packed_pairs_python(
        distances, packed, min_sequence_separation, scorer
    )
