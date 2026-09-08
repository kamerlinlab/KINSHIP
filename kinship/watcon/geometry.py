"""Two-reference-angle classification of water interactions."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from kinship.contacts.detectors.base import Interaction


def angle_degrees(first: np.ndarray, vertex: np.ndarray, second: np.ndarray) -> float:
    """Return the angle first–vertex–second in degrees."""
    vector_a = np.asarray(first, dtype=float) - np.asarray(vertex, dtype=float)
    vector_b = np.asarray(second, dtype=float) - np.asarray(vertex, dtype=float)
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        raise ValueError("Cannot calculate an angle from coincident points")
    cosine = np.clip(np.dot(vector_a, vector_b) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _coordinate(info: Mapping[str, Any], metadata: Mapping[str, Any], prefix: str) -> np.ndarray:
    value = info.get("coordinate", info.get("coordinates", info.get("center")))
    if value is None:
        value = metadata.get(f"{prefix}_coordinate", metadata.get(f"{prefix}_coordinates"))
    if value is None:
        raise ValueError(f"Missing {prefix} coordinate in interaction metadata")
    return np.asarray(value, dtype=float).reshape(3)


def _endpoint_coordinate(endpoint, metadata: Mapping[str, Any], prefix: str) -> np.ndarray:
    if endpoint.coordinate is not None:
        return np.asarray(endpoint.coordinate, dtype=float).reshape(3)
    return _coordinate(endpoint.attributes, metadata, prefix)


def classify_water_geometry(
    interactions: Sequence[Interaction],
    reference1: np.ndarray,
    reference2: np.ndarray,
    *,
    structure_id: str = "",
    frame: int | None = None,
) -> pd.DataFrame:
    """Calculate two water-centered reference angles per water–macro edge."""
    first_reference = np.asarray(reference1, dtype=float).reshape(3)
    second_reference = np.asarray(reference2, dtype=float).reshape(3)
    if np.allclose(first_reference, second_reference):
        raise ValueError("reference1 and reference2 must be distinct")

    rows = []
    for interaction in interactions:
        first_water = interaction.endpoint1.is_water
        second_water = interaction.endpoint2.is_water
        if first_water == second_water:
            continue
        if first_water:
            water = interaction.endpoint1
            macro = interaction.endpoint2
            water_prefix, macro_prefix = "res1", "res2"
        else:
            water = interaction.endpoint2
            macro = interaction.endpoint1
            water_prefix, macro_prefix = "res2", "res1"
        water_info = water.water_info
        water_coordinate = _endpoint_coordinate(water, interaction.metadata, water_prefix)
        macro_coordinate = _endpoint_coordinate(macro, interaction.metadata, macro_prefix)
        water_id = water_info.get("site_id", water_info.get("water_id", water.number))
        residue = macro.node_id()
        residue_part = macro.part
        rows.append(
            {
                "structure": structure_id,
                "frame": frame,
                "residue": residue,
                "residue_part": residue_part,
                "water_id": water_id,
                "angle_1": angle_degrees(macro_coordinate, water_coordinate, first_reference),
                "angle_2": angle_degrees(macro_coordinate, water_coordinate, second_reference),
                "macromolecule_coordinate": macro_coordinate,
                "water_coordinate": water_coordinate,
            }
        )
    return pd.DataFrame(rows)


def cluster_angle_pairs(
    geometry: pd.DataFrame,
    *,
    method: str = "dbscan",
    eps: float = 10.0,
    min_samples: int = 3,
) -> pd.DataFrame:
    """Cluster angle pairs independently for each mapped residue."""
    required = {"residue", "angle_1", "angle_2"}
    missing = required.difference(geometry.columns)
    if missing:
        raise ValueError(f"geometry is missing columns: {sorted(missing)}")
    if geometry.empty:
        return pd.DataFrame(
            columns=[
                "residue", "cluster", "count", "frequency",
                "angle_1_center", "angle_2_center", "representative_index",
            ]
        )

    from sklearn.cluster import DBSCAN, HDBSCAN

    rows = []
    for residue, group in geometry.groupby("residue", sort=True):
        values = group[["angle_1", "angle_2"]].to_numpy(dtype=float)
        if method.lower() == "dbscan":
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(values)
        elif method.lower() == "hdbscan":
            labels = HDBSCAN(
                min_cluster_size=min_samples,
                cluster_selection_epsilon=max(eps, 0.0),
            ).fit_predict(values)
        else:
            raise ValueError("method must be 'dbscan' or 'hdbscan'")

        for label in sorted(set(labels) - {-1}):
            mask = labels == label
            members = values[mask]
            center = members.mean(axis=0)
            member_indices = group.index.to_numpy()[mask]
            representative = int(member_indices[np.argmin(np.linalg.norm(members - center, axis=1))])
            rows.append(
                {
                    "residue": residue,
                    "cluster": int(label),
                    "count": int(mask.sum()),
                    "frequency": float(mask.mean()),
                    "angle_1_center": float(center[0]),
                    "angle_2_center": float(center[1]),
                    "representative_index": representative,
                }
            )
    return pd.DataFrame(rows)
