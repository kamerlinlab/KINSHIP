# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Compiled unique-pair contact scoring for the fast trajectory path."""

from libc.math cimport exp, INFINITY
import numpy as np

cdef int SCORER_BINARY = 0
cdef int SCORER_SIGMOID = 1


cdef double _pair_score(
    double[:, ::1] distances,
    long[:] indices,
    long start_i,
    long end_i,
    long start_j,
    long end_j,
    double *minimum_out,
    int kind,
    double cutoff,
    double midpoint,
    double steepness,
) noexcept nogil:
    cdef long atom_i, atom_j, a, b
    cdef double distance, minimum, total, term
    minimum = INFINITY
    total = 0.0
    for a in range(start_i, end_i):
        atom_i = indices[a]
        for b in range(start_j, end_j):
            atom_j = indices[b]
            distance = distances[atom_i, atom_j]
            if distance < minimum:
                minimum = distance
            if kind == SCORER_SIGMOID and distance <= cutoff:
                term = steepness * (distance - midpoint)
                total += 1.0 / (1.0 + exp(term))
    minimum_out[0] = minimum
    if kind == SCORER_BINARY:
        if minimum <= cutoff:
            return 1.0
        return 0.0
    return total


def score_pairs(
    double[:, ::1] distances,
    long[:] residue_ids,
    long[:] starts,
    long[:] ends,
    long[:] indices,
    unsigned char[:] is_protein,
    int min_sequence_separation,
    double max_heavy_dist,
    int kind,
    double cutoff,
    double midpoint,
    double steepness,
):
    cdef Py_ssize_t n_residues = residue_ids.shape[0]
    cdef Py_ssize_t first_index, second_index
    cdef double minimum
    cdef double score
    cdef list pair_first = []
    cdef list pair_second = []
    cdef list pair_scores = []
    cdef list pair_minima = []
    cdef long first_id, second_id

    for first_index in range(n_residues):
        first_id = residue_ids[first_index]
        for second_index in range(first_index + 1, n_residues):
            second_id = residue_ids[second_index]
            if is_protein[first_index] and is_protein[second_index]:
                if second_id - first_id < min_sequence_separation and first_id - second_id < min_sequence_separation:
                    continue
            score = _pair_score(
                distances,
                indices,
                starts[first_index],
                ends[first_index],
                starts[second_index],
                ends[second_index],
                &minimum,
                kind,
                cutoff,
                midpoint,
                steepness,
            )
            if minimum > max_heavy_dist:
                continue
            if kind == SCORER_SIGMOID:
                score = round(score, 4)
            pair_first.append(first_id)
            pair_second.append(second_id)
            pair_scores.append(score)
            pair_minima.append(minimum)

    return (
        np.asarray(pair_first, dtype=np.int64),
        np.asarray(pair_second, dtype=np.int64),
        np.asarray(pair_scores, dtype=np.float64),
        np.asarray(pair_minima, dtype=np.float64),
    )
