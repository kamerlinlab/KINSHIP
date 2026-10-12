"""Score one residue pair from its atom-pair distances."""

from __future__ import annotations

import numpy as np

from kinship.contacts.scorers import Scorer, SigmoidScorer


def score_residue_distances(
    distances: np.ndarray,
    scorer: Scorer | None = None,
    distance_cutoff: float = 6.0,
) -> float:
    scorer = scorer or SigmoidScorer(cutoff=distance_cutoff)
    return float(scorer.score_array(np.asarray(distances, dtype=float)))
