"""Shared analyze() defaults, unused-option warnings, and water-shell clauses."""

from __future__ import annotations

import os
import warnings
from typing import Mapping, Optional

from kinship.contacts.constants import DEFAULT_WATER_NAMES, SITE_CUTOFF

ANALYZE_DEFAULTS = {
    "stride": 1,
    "fast": True,
    "ligands": None,
    "include_waters": False,
    "water_mode": "individual",
    "water_shell_radius": 8.0,
    "water_names": DEFAULT_WATER_NAMES,
    "n_jobs": 1,
    "water_contacts_only": False,
    "active_region": None,
    "active_region_radius": 8.0,
    "active_region_com": False,
    "active_region_only": True,
    "site_density_threshold": 1.0,
    "site_grid_spacing": 0.5,
    "site_output": "water_density",
    "site_cutoff": SITE_CUTOFF,
    "water_model": "TIP3P",
    "scratch_dir": None,
    "verbose": True,
}

_SITE_OPTIONS = (
    "site_density_threshold",
    "site_grid_spacing",
    "site_output",
    "site_cutoff",
    "water_model",
)
_REGION_OPTIONS = (
    "active_region",
    "active_region_radius",
    "active_region_com",
    "active_region_only",
)
_WATER_OPTIONS = (
    "water_shell_radius",
    "water_mode",
    "water_names",
    "water_contacts_only",
    *_SITE_OPTIONS,
)


def water_shell_clause(radius: Optional[float], ligand_selection: Optional[str] = None) -> str:
    """Clause keeping waters within ``radius`` Å of the macromolecule or named ligands.

    Empty for every water when ``radius`` is None.
    """
    from kinship.contacts.selections import water_shell_selection

    shell = water_shell_selection(radius, ligand_selection)
    return f" and {shell}" if shell else ""


def validate_stride_jobs(stride: int, n_jobs: int) -> None:
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0; use -1 for all CPUs")


def cpu_count(n_jobs: int) -> int:
    """Positive worker count: ``n_jobs``, or every CPU when negative."""
    validate_stride_jobs(1, n_jobs)
    if n_jobs > 0:
        return int(n_jobs)
    return os.cpu_count() or 1


def warn_unused(mode: str, values: Mapping[str, object]) -> None:
    """Warn when a non-default option cannot affect this analysis mode."""
    unused = _unused_names(mode, values)
    for name in sorted(unused):
        if name not in values:
            continue
        if _differs(name, values[name]):
            warnings.warn(
                f"{name} has no effect in {mode} analysis",
                UserWarning,
                stacklevel=3,
            )


def _differs(name: str, value: object) -> bool:
    default = ANALYZE_DEFAULTS.get(name)
    if name == "water_names":
        return set(value or ()) != set(default or ())
    return value != default


def _unused_names(mode: str, values: Mapping[str, object]) -> set[str]:
    names: set[str] = set()
    include_waters = bool(values.get("include_waters", False))
    water_mode = values.get("water_mode", "individual")
    active_region = values.get("active_region")
    if mode == "single-frame":
        names.update({"fast", "stride", "n_jobs", "scratch_dir", *_SITE_OPTIONS, *_REGION_OPTIONS})
    elif mode == "detailed" and water_mode != "clustered":
        # Detailed scratch files hold only the clustered-mode aligned trajectory.
        names.update({"scratch_dir", *_SITE_OPTIONS})
    elif water_mode != "clustered":
        names.update(_SITE_OPTIONS)
    if not include_waters:
        # The active region limits waters only.
        names.update(_WATER_OPTIONS, _REGION_OPTIONS)
    if active_region and values.get("active_region_only", True):
        names.add("water_shell_radius")
    if not active_region:
        names.update({"active_region_radius", "active_region_com", "active_region_only"})
    return names
