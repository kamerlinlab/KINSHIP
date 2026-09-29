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
    threshold: float = 0.5,
    assignment_cutoff: float = 1.5,
    output_path: Optional[str] = None,
    retain_observations: bool = True,
) -> WaterSiteResult:
    """Find local maxima in an MDAnalysis water-density grid.

    ``threshold`` is the average number of selected waters in a grid cell.
    A water that stays in one cell for the whole trajectory contributes 1.
    The grid covers every frame of ``water_selection``. An active-region
    ``sphzone`` moves with its reference, so a box taken from one frame
    drops the rest of the shell.

    Occupancy on the resulting sites is the fraction of trajectory frames
    assigned to each maximum.
    """
    from MDAnalysis.analysis import align, density
    from scipy.ndimage import maximum_filter

    if threshold < 0 or delta <= 0:
        raise ValueError("threshold must be non-negative and delta must be positive")
    aligned_path = None
    if alignment_selection:
        import tempfile

        aligned = tempfile.NamedTemporaryFile(suffix=".dcd", delete=False)
        aligned.close()
        align.AlignTraj(
            universe,
            universe,
            select=alignment_selection,
            filename=aligned.name,
            in_memory=False,
        ).run()
        aligned_path = aligned.name
        universe.load_new(aligned_path, in_memory=False)

    from kinship.contacts.fast.active_region import abort_if_water_group_too_large

    selection = water_selection or f"resname {' '.join(water_names)} and name O*"
    waters = universe.select_atoms(selection, updating=True)
    abort_if_water_group_too_large(universe, waters)
    meta = {"threshold": threshold, "delta": delta}
    if aligned_path:
        # Workers must score this file. Site centers are in the aligned frame,
        # and the original trajectory is not.
        meta["aligned_trajectory"] = aligned_path
    box = _selection_box(universe, waters)
    if box is None:
        meta["max_count"] = 0.0
        return WaterSiteResult(
            {}, np.array([], dtype=int), np.empty((0, 3)), method="density", metadata=meta
        )
    center, xdim, ydim, zdim = box

    # padding=0: the box already includes the margin, and a positive padding
    # only emits a warning for a user-defined grid.
    density_analysis = density.DensityAnalysis(
        waters,
        delta=delta,
        padding=0.0,
        gridcenter=center,
        xdim=xdim,
        ydim=ydim,
        zdim=zdim,
    ).run()
    grid = density_analysis.results.density
    counts = _average_counts(grid)
    meta["max_count"] = float(counts.max()) if counts.size else 0.0
    maxima = counts == maximum_filter(counts, footprint=np.ones((3, 3, 3)))
    indices = np.argwhere(maxima & (counts >= threshold))
    coordinates = np.asarray([grid.origin + index * grid.delta for index in indices])
    centers = {site_id: coordinate for site_id, coordinate in enumerate(as_xyz(coordinates))}
    grid_density = {site_id: float(counts[tuple(index)]) for site_id, index in enumerate(indices)}

    if retain_observations:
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
    else:
        water_coordinates = np.empty((0, 3))
        frame_indices = np.array([], dtype=int)
        water_ids = np.array([], dtype=int)
        assignments = np.array([], dtype=int)
        metadata = {
            site_id: {"grid_density": density_value}
            for site_id, density_value in grid_density.items()
        }
    result = WaterSiteResult(
        sites_from_metadata(centers, metadata),
        assignments,
        water_coordinates,
        frame_indices,
        water_ids,
        method="density",
        metadata=meta,
    )
    if output_path:
        grid.export(str(Path(output_path).with_suffix(".dx")), type="double")
        export_sites_to_pdb(result.sites.values(), str(Path(output_path).with_suffix(".pdb")))
    return result


def _selection_box(universe, atomgroup, padding: float = 2.0):
    """Box that contains ``atomgroup`` on every frame, plus ``padding`` Å.

    DensityAnalysis otherwise sizes its grid from the current frame. An
    updating ``sphzone`` follows a moving ligand, so waters from the other
    frames land outside that box and never enter the histogram.
    """
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    saw_atoms = False
    for _ in universe.trajectory:
        if len(atomgroup) == 0:
            continue
        positions = np.asarray(atomgroup.positions, dtype=float)
        lo = np.minimum(lo, positions.min(axis=0))
        hi = np.maximum(hi, positions.max(axis=0))
        saw_atoms = True
    if len(universe.trajectory):
        universe.trajectory[0]
    if not saw_atoms:
        return None
    lo = lo - padding
    hi = hi + padding
    span = hi - lo
    center = (lo + hi) / 2.0
    return center, float(span[0]), float(span[1]), float(span[2])


def _average_counts(grid) -> np.ndarray:
    """Average number of atoms in each cell.

    ``Density.grid`` is atoms per Å³. Multiplying by the cell volume returns
    the histogram average, so the site cutoff is a water count rather than a
    density in Å⁻³.
    """
    edges = grid.edges
    widths = [np.diff(np.asarray(edge, dtype=float)) for edge in edges]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    return np.asarray(grid.grid, dtype=float) * volume
