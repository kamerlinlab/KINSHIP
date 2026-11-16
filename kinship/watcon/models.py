"""Results of WatCon network and conservation analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Mapping

import pandas as pd

from kinship.water.models import WaterSite, serializable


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
        return serializable(asdict(self))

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
            "metadata": serializable(dict(self.metadata)),
        }

    # Columns are named so an empty result still has them, for sorting and filtering.

    def sites_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [site.to_dict() for site in self.sites.values()],
            columns=[item.name for item in fields(WaterSite)],
        )

    def edges_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"edge": edge, "conservation": score}
                for edge, score in self.edge_conservation.items()
            ],
            columns=["edge", "conservation"],
        )

    def commonality_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"structure": structure, "commonality": score}
                for structure, score in self.commonality.items()
            ],
            columns=["structure", "commonality"],
        )
