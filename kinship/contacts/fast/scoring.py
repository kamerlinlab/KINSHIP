"""Vectorized per-frame contact scoring."""

import numpy as np

from kinship.contacts.scorers import Scorer, SigmoidScorer


def score_residue_distances(
    distances: np.ndarray,
    scorer: Scorer | None = None,
    distance_cutoff: float = 6.0,
) -> float:
    scorer = scorer or SigmoidScorer(dist_cutoff=distance_cutoff)
    return float(scorer.score_array(np.asarray(distances, dtype=float)))
