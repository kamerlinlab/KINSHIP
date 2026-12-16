"""Cluster water coordinates with HDBSCAN, DBSCAN, or OPTICS."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from kinship.water.coordinates import as_xyz
from kinship.water.models import WaterSite, WaterSiteResult


def _fit_clusterer(
    coordinates: np.ndarray,
    method: str,
    min_samples: int,
    eps: float,
    n_jobs: int,
    **kwargs,
):
    from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS

    method = method.lower()
    if method == "dbscan":
        if eps <= 0:
            raise ValueError("eps must be positive for DBSCAN")
        return DBSCAN(eps=eps, min_samples=min_samples, n_jobs=n_jobs, **kwargs)
    if method == "optics":
        max_eps = eps if eps > 0 else np.inf
        return OPTICS(max_eps=max_eps, min_samples=min_samples, n_jobs=n_jobs, **kwargs)
    if method == "hdbscan":
        kwargs.pop("core_min_samples", None)
        return HDBSCAN(
            min_cluster_size=max(min_samples, 2),
            cluster_selection_epsilon=0.0,
            algorithm="kd_tree",
            n_jobs=n_jobs,
            **kwargs,
        )
    raise ValueError("method must be 'dbscan', 'hdbscan', or 'optics'")


def cluster_sites(
    water_coords: np.ndarray,
    method: str = "hdbscan",
    min_samples: int = 10,
    eps: float = 0.0,
    n_jobs: int = 1,
    *,
    frame_indices: Optional[np.ndarray] = None,
    water_ids: Optional[np.ndarray] = None,
    structure_id: Optional[str] = None,
    **kwargs,
) -> WaterSiteResult:
    """Cluster coordinates and return a structured site result."""
    coordinates = as_xyz(water_coords)
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if len(coordinates) == 0:
        return WaterSiteResult({}, np.array([], dtype=int), coordinates, method=method)
    # HDBSCAN and OPTICS raise on fewer points than the smallest cluster; no
    # cluster can form then, so every water is noise.
    smallest = {"hdbscan": max(min_samples, 2), "optics": min_samples}.get(method.lower())
    if smallest is not None and len(coordinates) < smallest:
        return WaterSiteResult(
            {}, np.full(len(coordinates), -1, dtype=int), coordinates, method=method.lower()
        )

    clusterer = _fit_clusterer(coordinates, method, min_samples, eps, n_jobs, **kwargs)
    assignments = np.asarray(clusterer.fit_predict(coordinates), dtype=int)
    centers = {
        int(label): coordinates[assignments == label].mean(axis=0)
        for label in np.unique(assignments)
        if label != -1
    }
    metadata = get_cluster_metadata(
        coordinates,
        assignments,
        centers,
        frame_indices=frame_indices,
        water_ids=water_ids,
    )
    sites = sites_from_metadata(centers, metadata, structure_id)
    return WaterSiteResult(
        sites=sites,
        assignments=assignments,
        coordinates=coordinates,
        frame_indices=np.array([]) if frame_indices is None else frame_indices,
        water_ids=np.array([]) if water_ids is None else water_ids,
        method=method.lower(),
    )


def get_cluster_metadata(
    water_coords: np.ndarray,
    cluster_labels: np.ndarray,
    cluster_centers: Mapping[int, np.ndarray],
    density_values: Optional[Mapping[int, float]] = None,
    *,
    frame_indices: Optional[np.ndarray] = None,
    water_ids: Optional[np.ndarray] = None,
) -> Dict[int, Dict[str, Any]]:
    """Calculate size, spread, radius, occupancy, and density per site."""
    coordinates = as_xyz(water_coords)
    labels = np.asarray(cluster_labels, dtype=int)
    if len(labels) != len(coordinates):
        raise ValueError("cluster_labels and water_coords must have equal length")

    frame_values = None if frame_indices is None else np.asarray(frame_indices, dtype=int)
    water_values = None if water_ids is None else np.asarray(water_ids, dtype=int)
    total_frames = len(np.unique(frame_values)) if frame_values is not None else 0
    metadata: Dict[int, Dict[str, Any]] = {}

    for site_id, center_value in cluster_centers.items():
        center = np.asarray(center_value, dtype=float)
        mask = labels == int(site_id)
        members = coordinates[mask]
        if len(members) == 0:
            continue
        radii = np.linalg.norm(members - center, axis=1)
        radius = float(radii.max(initial=0.0))
        volume = (4.0 / 3.0) * np.pi * radius**3
        occupied_frames = (
            tuple(int(value) for value in np.unique(frame_values[mask]))
            if frame_values is not None
            else ()
        )
        occupancy = len(occupied_frames) / total_frames if total_frames else len(members) / len(coordinates)
        metadata[int(site_id)] = {
            "size": int(mask.sum()),
            "center": center,
            "std_dev": np.std(members, axis=0),
            "radius": radius,
            "occupancy": float(occupancy),
            "density": float(len(members) / volume) if volume > 0 else 0.0,
            "contributing_frames": occupied_frames,
            "contributing_waters": (
                tuple(int(value) for value in np.unique(water_values[mask]))
                if water_values is not None
                else ()
            ),
        }
        if density_values is not None and int(site_id) in density_values:
            metadata[int(site_id)]["grid_density"] = float(density_values[int(site_id)])
    return metadata


def sites_from_metadata(
    centers: Mapping[int, np.ndarray],
    metadata: Mapping[int, Mapping[str, Any]],
    structure_id: Optional[str] = None,
) -> Dict[int, WaterSite]:
    sites = {}
    for site_id, center in centers.items():
        values = metadata.get(site_id, {})
        sites[site_id] = WaterSite(
            site_id=site_id,
            center=center,
            occupancy=float(values.get("occupancy", 0.0)),
            density=float(values.get("grid_density", values.get("density", 0.0))),
            radius=float(values.get("radius", 0.0)),
            spread=np.asarray(values.get("std_dev", np.zeros(3))),
            structure_id=structure_id,
            contributing_waters=tuple(values.get("contributing_waters", ())),
            contributing_frames=tuple(values.get("contributing_frames", ())),
            metadata={"size": int(values.get("size", 0))},
        )
    return sites
