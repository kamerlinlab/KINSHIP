"""Per-frame residue-pair contact scores from a capped neighbor search."""

from __future__ import annotations

import numpy as np
from MDAnalysis.lib.distances import calc_bonds, distance_array, self_capped_distance

from kinship.contacts.constants import MAX_HEAVY_DIST
from kinship.contacts.scorers import BinaryScorer, Scorer, SigmoidScorer

_EMPTY = (
    np.empty(0, dtype=np.int64),
    np.empty(0, dtype=np.int64),
    np.empty(0, dtype=np.float64),
    np.empty(0, dtype=np.float64),
)


def score_residue_pairs(
    positions: np.ndarray,
    atom_resids: np.ndarray,
    protein_resids,
    min_sequence_separation: int,
    scorer: Scorer | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score residue pairs whose closest heavy atoms are within ``MAX_HEAVY_DIST``.

    ``atom_resids[i]`` is the residue of ``positions[i]``. Protein pairs closer
    than ``min_sequence_separation`` in sequence are skipped. Returns
    ``(first, second, scores, minima)`` with ``first < second``, sorted.
    Distances are not wrapped across periodic boundaries.
    """
    scorer = scorer or SigmoidScorer()
    sigmoid = type(scorer) is SigmoidScorer
    cap = max(MAX_HEAVY_DIST, scorer.cutoff) if sigmoid else MAX_HEAVY_DIST
    positions = np.asarray(positions, dtype=np.float32)
    atom_resids = np.asarray(atom_resids, dtype=np.int64)
    if len(positions) < 2:
        return _EMPTY

    # The 0.01 Å margin keeps pairs at exactly the cap; exact tests follow.
    atom_pairs = self_capped_distance(positions, cap + 0.01, box=None, return_distances=False)
    residues, residue_of = np.unique(atom_resids, return_inverse=True)
    left, right = residue_of[atom_pairs[:, 0]], residue_of[atom_pairs[:, 1]]
    swap = left > right
    low_atom = np.where(swap, atom_pairs[:, 1], atom_pairs[:, 0])
    high_atom = np.where(swap, atom_pairs[:, 0], atom_pairs[:, 1])
    low, high = np.minimum(left, right), np.maximum(left, right)

    is_protein = np.isin(residues, np.asarray(protein_resids, dtype=np.int64))
    near_in_sequence = residues[high] - residues[low] < min_sequence_separation
    keep = (low != high) & ~(is_protein[low] & is_protein[high] & near_in_sequence)
    if not keep.any():
        return _EMPTY
    low, high, low_atom, high_atom = low[keep], high[keep], low_atom[keep], high_atom[keep]

    key = low * len(residues) + high
    order = np.lexsort((high_atom, low_atom, key))
    key, low_atom, high_atom = key[order], low_atom[order], high_atom[order]
    distances = calc_bonds(positions[low_atom], positions[high_atom])

    pair_keys, group = np.unique(key, return_inverse=True)
    minima = np.full(len(pair_keys), np.inf)
    np.minimum.at(minima, group, distances)
    kept = minima <= MAX_HEAVY_DIST
    first = residues[pair_keys // len(residues)]
    second = residues[pair_keys % len(residues)]

    if type(scorer) is BinaryScorer:
        scores = (minima <= scorer.cutoff).astype(np.float64)
    elif sigmoid:
        within = distances <= scorer.cutoff
        terms = 1.0 / (1.0 + np.exp(scorer.steepness * (distances[within] - scorer.midpoint)))
        scores = np.round(np.bincount(group[within], weights=terms, minlength=len(pair_keys)), 4)
    else:
        scores = _score_blocks(positions, residue_of, first, second, residues, kept, scorer)
    return first[kept], second[kept], scores[kept], minima[kept]


def _score_blocks(positions, residue_of, first, second, residues, kept, scorer):
    """Score each kept pair from every atom-pair distance, for custom scorers."""
    scores = np.zeros(len(first))
    for index in np.flatnonzero(kept):
        a = positions[residue_of == np.searchsorted(residues, first[index])]
        b = positions[residue_of == np.searchsorted(residues, second[index])]
        scores[index] = float(scorer.score_array(distance_array(a, b)))
    return scores
