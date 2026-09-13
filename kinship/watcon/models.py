"""Result models shared by WatCon analysis modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd


def _serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serializable(item) for item in value]
    return value


@dataclass(frozen=True)
class WaterSite:
    """A spatially defined water site.
    
    This is a more robust class to define a psuedo-residue based on a water cluster. 
    Original WatCon used a lot of this logic, but here we now have a clear container that 
    can be more flexibly used for further analysis.
    """
    site_id: int
    center: np.ndarray
    occupancy: float = 0.0  # structures in a conserved site, or frames at a density site
    density: float = 0.0
    radius: float = 0.0
    spread: np.ndarray = field(default_factory=lambda: np.zeros(3))
    structure_id: Optional[str] = None
    contributing_waters: tuple[int, ...] = ()
    contributing_frames: tuple[int, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float)
        spread = np.asarray(self.spread, dtype=float)
        if center.shape != (3,):
            raise ValueError("WaterSite.center must be a three-dimensional coordinate")
        if spread.shape != (3,):
            raise ValueError("WaterSite.spread must contain three values")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "spread", spread)

    def to_dict(self) -> Dict[str, Any]:
        return _serializable(asdict(self))

    def to_residue_name(self) -> str:
        return f"WCL{self.site_id}"


@dataclass(frozen=True)
class WaterSiteResult:
    """Coordinates, assignments, and sites produced by clustering."""

    sites: Mapping[int, WaterSite]
    assignments: np.ndarray
    coordinates: np.ndarray
    frame_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    water_ids: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    method: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.size == 0:
            coordinates = np.empty((0, 3), dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("WaterSiteResult.coordinates must have shape (n, 3)")
        assignments = np.asarray(self.assignments, dtype=int)
        if len(assignments) != len(coordinates):
            raise ValueError("assignments and coordinates must have the same length")
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "frame_indices", np.asarray(self.frame_indices, dtype=int))
        object.__setattr__(self, "water_ids", np.asarray(self.water_ids, dtype=int))

    @property
    def centers(self) -> Dict[int, np.ndarray]:
        return {site_id: site.center.copy() for site_id, site in self.sites.items()}

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([site.to_dict() for site in self.sites.values()])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sites": {str(site_id): site.to_dict() for site_id, site in self.sites.items()},
            "assignments": self.assignments.tolist(),
            "coordinates": self.coordinates.tolist(),
            "frame_indices": self.frame_indices.tolist(),
            "water_ids": self.water_ids.tolist(),
            "method": self.method,
            "metadata": _serializable(dict(self.metadata)),
        }


@dataclass(frozen=True)
class WaterAnalysisSummary:
    """Numerical summary of a water interaction network."""

    graph_density: float
    characteristic_path_length: float
    entropy: float
    interaction_counts: Mapping[str, int]
    component_sizes: tuple[int, ...]
    clustering_coefficients: Mapping[str, float]
    per_residue_hydration: Mapping[str, Mapping[str, float]]
    selection: str = "all"

    def to_dict(self) -> Dict[str, Any]:
        return _serializable(asdict(self))

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for residue, values in self.per_residue_hydration.items():
            rows.append({"residue": residue, **values})
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class WaterCommonalityResult:
    """Spatial site and edge conservation across structures."""

    sites: Mapping[int, WaterSite]
    commonality: Mapping[str, float]
    site_conservation: Mapping[int, float]
    edge_conservation: Mapping[tuple, float]
    conserved_edges: tuple[tuple, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sites": {str(key): site.to_dict() for key, site in self.sites.items()},
            "commonality": dict(self.commonality),
            "site_conservation": {str(key): value for key, value in self.site_conservation.items()},
            "edge_conservation": {str(key): value for key, value in self.edge_conservation.items()},
            "conserved_edges": [list(edge) for edge in self.conserved_edges],
            "metadata": _serializable(dict(self.metadata)),
        }

    def sites_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([site.to_dict() for site in self.sites.values()])

    def edges_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"edge": edge, "conservation": score}
                for edge, score in self.edge_conservation.items()
            ]
        )

    def commonality_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"structure": structure, "commonality": score}
                for structure, score in self.commonality.items()
            ]
        )


def sites_from_iterable(sites: Iterable[WaterSite]) -> Dict[int, WaterSite]:
    """Index sites by ID while rejecting duplicate IDs."""
    result: Dict[int, WaterSite] = {}
    for site in sites:
        if site.site_id in result:
            raise ValueError(f"Duplicate water site ID: {site.site_id}")
        result[site.site_id] = site
    return result
