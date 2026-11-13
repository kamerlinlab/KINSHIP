"""Find trajectory water sites as local maxima on a density grid."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from MDAnalysis import Universe

from kinship.core.constants import DEFAULT_WATER_NAMES, SITE_CUTOFF
from kinship.water.coordinates import (
    as_xyz,
    assign_waters_to_sites,
    extract_water_coordinates,
    export_sites_to_pdb,
)
from kinship.water.models import WaterSiteResult
from kinship.water.clustering import get_cluster_metadata, sites_from_metadata


def compute_density_sites(
    universe: Universe,
    water_names: Sequence[str] = tuple(DEFAULT_WATER_NAMES),
    *,
    water_selection: Optional[str] = None,
    alignment_selection: Optional[str] = "protein and name CA",
    site_grid_spacing: float = 0.5,
    site_density_threshold: float = 1.0,
    site_cutoff: float = SITE_CUTOFF,
    site_output: Optional[str] = None,
    site_id_offset: int = 0,
    water_model: str = "TIP3P",
    retain_observations: bool = True,
    scratch_dir: Optional[str] = None,
    topology: Optional[str] = None,
    box=None,
    step: int = 1,
) -> WaterSiteResult:
    """Find local maxima in an MDAnalysis water-density grid.

    ``site_density_threshold`` is a minimum on the ``water_model`` bulk scale,
    where 1 is bulk density, the same scale as the DX file. The grid covers
    every frame of ``water_selection`` plus 2 Å, because an updating
    ``sphzone`` moves.

    Only every ``step``-th frame is read, the frames contact analysis
    scores. Alignment writes those frames to a DCD in ``scratch_dir`` (the
    working directory if omitted), so frame ``i`` of the aligned trajectory
    is frame ``i * step`` of the original, and opens a separate Universe on
    it. The caller's Universe is left on its original trajectory.
    """
    from MDAnalysis.analysis import align, density
    from scipy.ndimage import maximum_filter

    from kinship.water.limits import inspect_water_trajectory

    if site_density_threshold < 0 or site_grid_spacing <= 0:
        raise ValueError(
            "site_density_threshold must be non-negative and site_grid_spacing must be positive"
        )
    work = universe
    aligned_path = None
    if alignment_selection:
        import os
        import tempfile

        scratch = scratch_dir or os.getcwd()
        os.makedirs(scratch, exist_ok=True)
        aligned = tempfile.NamedTemporaryFile(
            prefix="kinship-aligned-", suffix=".dcd", dir=scratch, delete=False
        )
        aligned.close()
        align.AlignTraj(
            universe,
            universe,
            select=alignment_selection,
            filename=aligned.name,
            in_memory=False,
        ).run(step=step)
        aligned_path = aligned.name
        topology_file = topology or getattr(universe, "filename", None)
        if not topology_file:
            raise ValueError("Density alignment needs a topology path.")
        work = Universe(topology_file, aligned_path)
        step = 1  # the aligned trajectory holds only the strided frames

    selection = water_selection or f"resname {' '.join(water_names)} and name O*"
    waters = work.select_atoms(selection, updating=True)
    meta = {
        "site_density_threshold": site_density_threshold,
        "site_grid_spacing": site_grid_spacing,
    }
    if aligned_path:
        meta["aligned_trajectory"] = aligned_path
    if box is None:
        box = inspect_water_trajectory(work, waters, step=step)
    if box is None:
        meta["max_count"] = 0.0
        return WaterSiteResult(
            {}, np.array([], dtype=int), np.empty((0, 3)), method="density", metadata=meta
        )
    center, xdim, ydim, zdim = box

    density_analysis = density.DensityAnalysis(
        waters,
        delta=site_grid_spacing,
        padding=0.0,
        gridcenter=center,
        xdim=xdim,
        ydim=ydim,
        zdim=zdim,
    ).run(step=step)
    grid = density_analysis.results.density
    density_unit = _convert_water_density(grid, water_model)
    meta["water_model"] = density_unit
    density_values = np.asarray(grid.grid, dtype=float)
    meta["max_count"] = float(density_values.max()) if density_values.size else 0.0
    maxima = density_values == maximum_filter(density_values, size=3)
    indices = np.argwhere(maxima & (density_values >= site_density_threshold))
    coordinates = np.asarray([grid.origin + index * grid.delta for index in indices])
    centers = {site_id: coordinate for site_id, coordinate in enumerate(as_xyz(coordinates))}
    grid_density = {
        site_id: float(density_values[tuple(index)]) for site_id, index in enumerate(indices)
    }

    if retain_observations:
        water_coordinates, frame_indices, water_ids = extract_water_coordinates(
            work,
            selection=water_selection,
            frames=range(0, len(work.trajectory), step),
            water_names=water_names,
        )
        assignments, _, _ = assign_waters_to_sites(
            water_coordinates, centers, site_cutoff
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
    if site_output:
        dx_path = Path(site_output).with_suffix(".dx")
        hotspot_path = Path(site_output).with_suffix(".pdb")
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
            aligned_pdb = hotspot_path.with_name(f"{hotspot_path.stem}_aligned.pdb")
            work.trajectory[0]
            work.atoms.write(str(aligned_pdb))
            meta["density_aligned_pdb"] = str(aligned_pdb)
    return result


def _convert_water_density(grid, water_model: str) -> str:
    """Rescale a density grid to bulk units. The default, TIP3P, warns."""
    aliases = {"TIP3P": "TIP3P", "TIP4P": "TIP4P", "SPC": "SPC", "WATER": "water"}
    requested = str(water_model).strip()
    unit = aliases.get(requested.upper(), requested)
    if unit == "TIP3P":
        warnings.warn(
            "Water density was converted assuming TIP3P, which is the default."
            " Pass water_model ('TIP4P', 'SPC', or 'water') if the solvent model"
            " is different.",
            UserWarning,
            stacklevel=3,
        )
    grid.convert_density(unit)
    return unit
