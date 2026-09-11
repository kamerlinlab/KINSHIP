"""Numerical water-coordinate clustering and density-site extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.watcon.models import WaterSite, WaterSiteResult

logger = logging.getLogger(__name__)

# Backwards-compatible name; WaterSite is the canonical representation.
WaterCluster = WaterSite


def _coordinates(values: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(values, dtype=float)
    if coordinates.size == 0:
        return np.empty((0, 3), dtype=float)
    try:
        return coordinates.reshape(-1, 3)
    except ValueError as exc:
        raise ValueError("Water coordinates must have shape (n, 3)") from exc


def extract_water_coordinates(
    universe: Universe,
    selection: Optional[str] = None,
    frames: Optional[Iterable[int]] = None,
    water_names: Sequence[str] = tuple(DEFAULT_WATER_NAMES),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect water-oxygen coordinates, frame indices, and residue IDs."""
    water_selection = f"resname {' '.join(water_names)} and name O*"
    if selection:
        water_selection = f"({water_selection}) and ({selection})"
    waters = universe.select_atoms(water_selection, updating=bool(selection))

    requested = None if frames is None else set(frames)
    coordinates, frame_indices, water_ids = [], [], []
    for frame_index, _ in enumerate(universe.trajectory):
        if requested is not None and frame_index not in requested:
            continue
        coordinates.extend(waters.positions.copy())
        frame_indices.extend([frame_index] * len(waters))
        water_ids.extend(waters.resids.astype(int))

    return (
        _coordinates(np.asarray(coordinates)),
        np.asarray(frame_indices, dtype=int),
        np.asarray(water_ids, dtype=int),
    )


def assign_waters_to_sites(
    water_positions: np.ndarray,
    site_centroids: Mapping[int, np.ndarray],
    cutoff: float,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, Dict[str, Any]]]:
    """Assign every coordinate to its nearest site within ``cutoff``."""
    positions = _coordinates(water_positions)
    centers = {int(key): np.asarray(value, dtype=float) for key, value in site_centroids.items()}
    if not centers:
        return np.full(len(positions), -1, dtype=int), {}, {}
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")

    site_ids = list(centers)
    center_array = np.vstack([centers[site_id] for site_id in site_ids])
    distances = distance_array(positions, center_array)
    nearest = np.argmin(distances, axis=1)
    assignments = np.full(len(positions), -1, dtype=int)
    accepted = distances[np.arange(len(positions)), nearest] <= cutoff
    assignments[accepted] = np.asarray(site_ids, dtype=int)[nearest[accepted]]
    metadata = get_cluster_metadata(positions, assignments, centers)
    return assignments, centers, metadata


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
    coordinates = _coordinates(water_coords)
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if len(coordinates) == 0:
        return WaterSiteResult({}, np.array([], dtype=int), coordinates, method=method)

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
    sites = _sites_from_metadata(centers, metadata, structure_id)
    return WaterSiteResult(
        sites=sites,
        assignments=assignments,
        coordinates=coordinates,
        frame_indices=np.array([]) if frame_indices is None else frame_indices,
        water_ids=np.array([]) if water_ids is None else water_ids,
        method=method.lower(),
    )


def cluster_water_coordinates(
    water_coords: np.ndarray,
    method: str = "hdbscan",
    min_samples: int = 10,
    eps: float = 0.0,
    n_jobs: int = 1,
    **kwargs,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, Dict[str, Any]]]:
    """Compatibility wrapper returning ``(labels, centers, metadata)``."""
    result = cluster_sites(
        water_coords, method, min_samples, eps, n_jobs, **kwargs
    )
    metadata = {site_id: site.to_dict() for site_id, site in result.sites.items()}
    return result.assignments, result.centers, metadata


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
    coordinates = _coordinates(water_coords)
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


def _sites_from_metadata(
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


def compute_density_sites(
    universe: Universe,
    water_names: Sequence[str] = tuple(DEFAULT_WATER_NAMES),
    *,
    water_selection: Optional[str] = None,
    alignment_selection: Optional[str] = "protein and name CA",
    delta: float = 1.0,
    threshold: float = 1.5,
    assignment_cutoff: float = 1.5,
    output_path: Optional[str] = None,
) -> WaterSiteResult:
    """Find local maxima in an MDAnalysis water-density grid."""
    from MDAnalysis.analysis import align, density
    from scipy.ndimage import maximum_filter

    if threshold < 0 or delta <= 0:
        raise ValueError("threshold must be non-negative and delta must be positive")
    if alignment_selection:
        align.AlignTraj(
            universe,
            universe,
            select=alignment_selection,
            in_memory=True,
        ).run()

    selection = water_selection or f"resname {' '.join(water_names)} and name O*"
    waters = universe.select_atoms(selection, updating=True)
    if len(waters) == 0:
        return WaterSiteResult({}, np.array([], dtype=int), np.empty((0, 3)), method="density")

    density_analysis = density.DensityAnalysis(waters, delta=delta).run()
    grid = density_analysis.results.density
    data = np.asarray(grid.grid)
    maxima = data == maximum_filter(data, footprint=np.ones((3, 3, 3)))
    indices = np.argwhere(maxima & (data > threshold))
    coordinates = np.asarray([grid.origin + index * grid.delta for index in indices])
    centers = {site_id: coordinate for site_id, coordinate in enumerate(_coordinates(coordinates))}
    grid_density = {site_id: float(data[tuple(index)]) for site_id, index in enumerate(indices)}

    water_coordinates, frame_indices, water_ids = extract_water_coordinates(
        universe, selection=water_selection, water_names=water_names
    )
    assignments, _, metadata = assign_waters_to_sites(
        water_coordinates, centers, assignment_cutoff
    )
    metadata = get_cluster_metadata(
        water_coordinates,
        assignments,
        centers,
        grid_density,
        frame_indices=frame_indices,
        water_ids=water_ids,
    )
    sites = _sites_from_metadata(centers, metadata)
    result = WaterSiteResult(
        sites,
        assignments,
        water_coordinates,
        frame_indices,
        water_ids,
        method="density",
        metadata={"threshold": threshold, "delta": delta},
    )
    if output_path:
        grid.export(str(Path(output_path).with_suffix(".dx")), type="double")
        export_sites_to_pdb(result.sites.values(), str(Path(output_path).with_suffix(".pdb")))
    return result


def compute_water_density_sites(
    universe: Universe,
    source_file: Optional[str] = None,
    water_names: Sequence[str] = tuple(DEFAULT_WATER_NAMES),
    output_name: Optional[str] = None,
    alt_path: str = ".",
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """Compatibility wrapper used by the contact analyzer."""
    del source_file
    output_path = str(Path(alt_path) / output_name) if output_name else None
    result = compute_density_sites(
        universe,
        water_names,
        output_path=output_path,
        **kwargs,
    )
    density_values = np.asarray([site.density for site in result.sites.values()])
    return np.asarray(list(result.centers.values())), density_values, result.centers


def export_sites_to_pdb(sites: Iterable[WaterSite], output_path: str) -> None:
    """Write water sites as WCL pseudo-atoms, using occupancy as B-factor."""
    with open(output_path, "w", encoding="utf-8") as handle:
        for serial, site in enumerate(sites, start=1):
            x, y, z = site.center
            handle.write(
                f"HETATM{serial:5d}  O   WCL W{site.site_id:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{site.occupancy:6.2f}"
                "           O\n"
            )
