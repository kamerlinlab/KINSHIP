"""Per-frame residue-pair contact scores from a capped neighbor search."""

from __future__ import annotations

import numpy as np
from MDAnalysis.lib.distances import calc_bonds, distance_array, self_capped_distance

from kinship.core.constants import MAX_HEAVY_DIST
from kinship.contacts.scorers import BinaryScorer, Scorer, SigmoidScorer

_EMPTY = (
    np.empty(0, dtype=np.int64),
    np.empty(0, dtype=np.int64),
    np.empty(0, dtype=np.float64),
    np.empty(0, dtype=np.float64),
    np.empty(0, dtype=np.int64),
    np.empty(0, dtype=np.int64),
)

# Residue parts as bits, so the parts in contact on different frames combine with OR.
PART_NAMES = ("mc", "sc", "whole")
PART_BITS = {name: 1 << index for index, name in enumerate(PART_NAMES)}
# Heavy atoms this close mark the parts in contact, as in the van der Waals detector.
PART_CUTOFF = 4.5
# Main-chain atoms; a water oxygen named O counts as main chain, as in the detailed detectors.
_MAIN_CHAIN = ("N", "CA", "C", "O", "OXT")


def atom_part_bits(atoms, ligand_resids=()) -> np.ndarray:
    """Part bit of each atom: ``whole`` for a named ligand, else main chain or side chain by name."""
    bits = np.where(np.isin(atoms.names, _MAIN_CHAIN), PART_BITS["mc"], PART_BITS["sc"])
    if len(ligand_resids):
        bits[np.isin(atoms.resids, list(ligand_resids))] = PART_BITS["whole"]
    return bits.astype(np.int64)


def part_label(bits: int):
    """The one part in ``bits``, ``wc`` for several, or None for none."""
    names = [name for name in PART_NAMES if int(bits) & PART_BITS[name]]
    if not names:
        return None
    return names[0] if len(names) == 1 else "wc"


def score_residue_pairs(
    positions: np.ndarray,
    atom_resids: np.ndarray,
    protein_resids,
    min_sequence_separation: int,
    scorer: Scorer | None,
    atom_parts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score residue pairs whose closest heavy atoms are within ``MAX_HEAVY_DIST``.

    ``atom_resids[i]`` is the residue of ``positions[i]``. Protein pairs closer
    than ``min_sequence_separation`` in sequence are skipped. Returns
    ``(first, second, scores, minima, first_parts, second_parts)`` with
    ``first < second``, sorted. The parts are the OR of ``atom_parts`` bits
    of each residue's atoms within ``PART_CUTOFF`` of the other residue, or
    of the closest atoms when none are; zero without ``atom_parts``.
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
    first_parts = np.zeros(len(pair_keys), dtype=np.int64)
    second_parts = np.zeros(len(pair_keys), dtype=np.int64)
    if atom_parts is not None:
        atom_parts = np.asarray(atom_parts, dtype=np.int64)
        near = distances <= np.maximum(PART_CUTOFF, minima[group])
        np.bitwise_or.at(first_parts, group[near], atom_parts[low_atom[near]])
        np.bitwise_or.at(second_parts, group[near], atom_parts[high_atom[near]])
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
    return (
        first[kept], second[kept], scores[kept], minima[kept], first_parts[kept], second_parts[kept]
    )


def _score_blocks(positions, residue_of, first, second, residues, kept, scorer):
    """Score each kept pair from every atom-pair distance, for custom scorers."""
    scores = np.zeros(len(first))
    for index in np.flatnonzero(kept):
        a = positions[residue_of == np.searchsorted(residues, first[index])]
        b = positions[residue_of == np.searchsorted(residues, second[index])]
        scores[index] = float(scorer.score_array(distance_array(a, b)))
    return scores
