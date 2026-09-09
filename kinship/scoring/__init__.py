"""Shared scoring contracts and network defaults."""

from kinship.scoring.base import (
    KIF_PRESET,
    KIN_PRESET,
    WATCON_PRESET,
    NetworkScoringPreset,
    ScoreResult,
    ScoreStrategy,
)

__all__ = [
    "ScoreStrategy",
    "ScoreResult",
    "NetworkScoringPreset",
    "KIN_PRESET",
    "KIF_PRESET",
    "WATCON_PRESET",
]
