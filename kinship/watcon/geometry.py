"""Two-reference-angle classification of water interactions."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from kinship.contacts.detectors.base import Interaction
from kinship.watcon.analysis import is_water_name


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
        first_water = is_water_name(interaction.res1_name)
        second_water = is_water_name(interaction.res2_name)
        if first_water == second_water:
            continue
        if first_water:
            water_info = interaction.res1_water_info or {}
            macro_info = interaction.res2_water_info or {}
            water_coordinate = _coordinate(water_info, interaction.metadata, "res1")
            macro_coordinate = _coordinate(macro_info, interaction.metadata, "res2")
            water_id = water_info.get("site_id", water_info.get("water_id", interaction.res1_num))
            residue = f"{interaction.res2_name}-{interaction.res2_num}-{interaction.chain2}"
            residue_part = interaction.res2_part
        else:
            water_info = interaction.res2_water_info or {}
            macro_info = interaction.res1_water_info or {}
            water_coordinate = _coordinate(water_info, interaction.metadata, "res2")
            macro_coordinate = _coordinate(macro_info, interaction.metadata, "res1")
            water_id = water_info.get("site_id", water_info.get("water_id", interaction.res2_num))
            residue = f"{interaction.res1_name}-{interaction.res1_num}-{interaction.chain1}"
            residue_part = interaction.res1_part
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
