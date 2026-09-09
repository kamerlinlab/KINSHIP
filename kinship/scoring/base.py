"""Protocols for reusable contact and analysis scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import pandas as pd


class ScoreStrategy(Protocol):
    name: str

    def score(self, observations: pd.DataFrame, **context: Any) -> pd.Series:
        """Score every interaction column."""


@dataclass(frozen=True)
class ScoreResult:
    name: str
    values: pd.Series
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class NetworkScoringPreset:
    contact_channel: str
    analysis: str


KIN_PRESET = NetworkScoringPreset("binary", "conservation")
KIF_PRESET = NetworkScoringPreset("sigmoid", "regression")
WATCON_PRESET = NetworkScoringPreset("binary", "water_occupancy")
