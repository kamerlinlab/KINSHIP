"""Extract water oxygens, assign them to sites, and write site PDBs."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from MDAnalysis import Universe
from MDAnalysis.analysis.distances import distance_array

from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.watcon.models import WaterSite


def as_xyz(values: np.ndarray) -> np.ndarray:
    """Return coordinates as an (n, 3) array."""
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

    from kinship.contacts.fast.active_region import (
        abort_if_too_many_waters,
        water_molecule_count,
    )

    requested = None if frames is None else set(frames)
    coordinates, frame_indices, water_ids = [], [], []
    for frame_index, _ in enumerate(universe.trajectory):
        if requested is not None and frame_index not in requested:
            continue
        abort_if_too_many_waters(water_molecule_count(waters))
        coordinates.extend(waters.positions.copy())
        frame_indices.extend([frame_index] * len(waters))
        water_ids.extend(waters.resids.astype(int))

    return (
        as_xyz(np.asarray(coordinates)),
        np.asarray(frame_indices, dtype=int),
        np.asarray(water_ids, dtype=int),
    )


def assign_waters_to_sites(
    water_positions: np.ndarray,
    site_centroids: Mapping[int, np.ndarray],
    cutoff: float,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, Dict[str, Any]]]:
    """Assign every coordinate to its nearest site within ``cutoff``."""
    from kinship.watcon.watcon_clustering import get_cluster_metadata

    positions = as_xyz(water_positions)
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
