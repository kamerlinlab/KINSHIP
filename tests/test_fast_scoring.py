"""Unit tests for fast-path pair scoring (Python fallback vs Cython kernel)."""

import pytest
import numpy as np

from kinship.contacts.fast.scoring import (
    _score_pairs_cython,
    pack_residue_ranges,
    score_packed_pairs,
    score_packed_pairs_python,
)
from kinship.contacts.scorers import BinaryScorer, SigmoidScorer


def _toy_packed():
    residue_ranges = {
        1: np.array([0, 1], dtype=np.int64),
        2: np.array([2], dtype=np.int64),
        5: np.array([3, 4], dtype=np.int64),
        10: np.array([5], dtype=np.int64),
    }
    residue_ids = [1, 2, 5, 10]
    protein_resids = [1, 2, 5]
    return pack_residue_ranges(residue_ids, residue_ranges, protein_resids)


def _toy_distances():
    # 6 heavy atoms. Residues 1 and 2 are sequence-adjacent (sep < 3).
    distances = np.full((6, 6), 20.0, dtype=np.float64)
    np.fill_diagonal(distances, 0.0)
    distances[0, 3] = distances[3, 0] = 3.5
    distances[1, 4] = distances[4, 1] = 4.2
    distances[2, 5] = distances[5, 2] = 5.0
    distances[0, 2] = distances[2, 0] = 2.0
    return distances


def test_pack_residue_ranges_marks_protein_membership():
    packed = _toy_packed()
    assert list(packed.residue_ids) == [1, 2, 5, 10]
    assert list(packed.is_protein) == [1, 1, 1, 0]


def test_python_skips_close_sequence_pairs():
    packed = _toy_packed()
    first, second, scores, minima = score_packed_pairs_python(
        _toy_distances(), packed, min_sequence_separation=3, scorer=BinaryScorer()
    )
    pairs = set(zip(first.tolist(), second.tolist()))
    assert (1, 2) not in pairs
    assert (1, 5) in pairs
    assert (2, 10) in pairs


def test_binary_and_sigmoid_python_scores():
    packed = _toy_packed()
    distances = _toy_distances()
    _, _, binary_scores, binary_min = score_packed_pairs_python(
        distances, packed, 3, BinaryScorer(cutoff=4.5)
    )
    _, _, sigmoid_scores, sigmoid_min = score_packed_pairs_python(
        distances, packed, 3, SigmoidScorer()
    )
    assert binary_min.shape == sigmoid_min.shape
    assert np.any(binary_scores == 1.0)
    assert np.all(sigmoid_scores >= 0.0)


def test_cython_kernel_matches_python():
    if _score_pairs_cython is None:
        pytest.skip("Cython pair-scoring extension is not built")
    packed = _toy_packed()
    distances = _toy_distances()
    for scorer in (BinaryScorer(cutoff=4.5), SigmoidScorer()):
        py = score_packed_pairs(distances, packed, 3, scorer, use_cython=False)
        cy = score_packed_pairs(distances, packed, 3, scorer, use_cython=True)
        for left, right in zip(py, cy):
            np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-6)
