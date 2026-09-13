"""Find trajectory water sites as local maxima on a density grid."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from MDAnalysis import Universe

from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.watcon.coordinates import (
    as_xyz,
    assign_waters_to_sites,
    extract_water_coordinates,
    export_sites_to_pdb,
)
from kinship.watcon.models import WaterSiteResult
from kinship.watcon.watcon_clustering import get_cluster_metadata, sites_from_metadata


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
    """Find local maxima in an MDAnalysis water-density grid.

    Occupancy on the resulting sites is the fraction of trajectory frames
    assigned to each maximum.
    """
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
    centers = {site_id: coordinate for site_id, coordinate in enumerate(as_xyz(coordinates))}
    grid_density = {site_id: float(data[tuple(index)]) for site_id, index in enumerate(indices)}

    water_coordinates, frame_indices, water_ids = extract_water_coordinates(
        universe, selection=water_selection, water_names=water_names
    )
    assignments, _, _ = assign_waters_to_sites(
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
    result = WaterSiteResult(
        sites_from_metadata(centers, metadata),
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
