"""Find trajectory water sites as local maxima on a density grid."""

from __future__ import annotations

import warnings
from dataclasses import replace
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
    delta: float = 0.5,
    threshold: float = 1.0,
    assignment_cutoff: float = 1.5,
    output_path: Optional[str] = None,
    site_id_offset: int = 0,
    water_model: str = "TIP3P",
    retain_observations: bool = True,
) -> WaterSiteResult:
    """Find local maxima in an MDAnalysis water-density grid.

    The grid is converted to ``water_model`` bulk units before peaks are
    chosen. ``threshold`` is a minimum on those units, where 1 is bulk
    density, the same scale as the written DX file. Spacing is ``delta``
    (default 0.5 Å). The grid covers every frame of ``water_selection``.
    An active-region ``sphzone`` moves with its reference, so a box taken
    from one frame drops the rest of the shell.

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
    # Same numbers that are written to the DX. A cutoff on density*delta**3
    # asks for several times bulk water inside one 0.5 Å cell, which drops
    # every peak that is still obvious on the map.
    density_unit = _convert_water_density(grid, water_model)
    meta["water_model"] = density_unit
    density_values = np.asarray(grid.grid, dtype=float)
    meta["max_count"] = float(density_values.max()) if density_values.size else 0.0
    maxima = density_values == maximum_filter(density_values, size=3)
    indices = np.argwhere(maxima & (density_values >= threshold))
    coordinates = np.asarray([grid.origin + index * grid.delta for index in indices])
    centers = {site_id: coordinate for site_id, coordinate in enumerate(as_xyz(coordinates))}
    grid_density = {
        site_id: float(density_values[tuple(index)]) for site_id, index in enumerate(indices)
    }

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
            site_id: {"grid_density": density_value, "occupancy": density_value}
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
        dx_path = Path(output_path).with_suffix(".dx")
        hotspot_path = Path(output_path).with_suffix(".pdb")
        dx_path.parent.mkdir(parents=True, exist_ok=True)
        grid.export(str(dx_path), type="double")
        export_sites_to_pdb(
            (
                replace(site, site_id=int(site_id_offset) + int(site.site_id))
                for site in result.sites.values()
            ),
            str(hotspot_path),
        )
        meta["density_dx"] = str(dx_path)
        meta["density_sites"] = str(hotspot_path)
        if aligned_path:
            # The grid is in the protein-aligned frame, not the input trajectory.
            aligned_pdb = hotspot_path.with_name(f"{hotspot_path.stem}_aligned.pdb")
            universe.trajectory[0]
            universe.atoms.write(str(aligned_pdb))
            meta["density_aligned_pdb"] = str(aligned_pdb)
    return result


def _convert_water_density(grid, water_model: str) -> str:
    """Rescale a density grid to ``water_model`` bulk units.

    MDAnalysis names are ``TIP3P``, ``TIP4P``, ``SPC``, and ``water``. The
    default is TIP3P. Leaving that default in place warns, because the map
    could be wrong for a different solvent.
    """
    aliases = {"TIP3P": "TIP3P", "TIP4P": "TIP4P", "SPC": "SPC", "WATER": "water"}
    requested = str(water_model).strip()
    unit = aliases.get(requested.upper(), requested)
    if unit == "TIP3P":
        warnings.warn(
            "Water density was converted assuming TIP3P. Pass water_model "
            "('TIP4P', 'SPC', or 'water') if the solvent model is different.",
            UserWarning,
            stacklevel=3,
        )
    grid.convert_density(unit)
    return unit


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


