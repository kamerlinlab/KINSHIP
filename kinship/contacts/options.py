"""Options of one ContactAnalyzer.analyze() call, unused-option warnings, and water-shell clauses."""

from __future__ import annotations

import dataclasses
import os
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from kinship.core.constants import DEFAULT_WATER_NAMES, MIN_MEAN_CONTACT_SCORE, SITE_CUTOFF
from kinship.contacts.fast.active_region import active_region_selections
from kinship.contacts.selections import water_shell_selection


@dataclass(frozen=True)
class AnalysisOptions:
    """Every option of ``ContactAnalyzer.analyze``, with its default.

    ``analyze`` documents each option. The analysis passes this one object
    from ``analyze`` down to the fast and detailed paths and their worker
    processes, so a default is set here and nowhere else.
    """

    first_res: Optional[int] = None
    last_res: Optional[int] = None
    stride: int = 1
    fast: bool = True
    ligands: Any = None
    include_waters: bool = False
    water_mode: str = "individual"
    water_shell_radius: Optional[float] = 8.0
    water_names: Tuple[str, ...] = tuple(sorted(DEFAULT_WATER_NAMES))
    n_jobs: int = 1
    water_contacts_only: bool = False
    active_region: Optional[str] = None
    active_region_radius: float = 8.0
    active_region_com: bool = False
    active_region_only: bool = True
    site_density_threshold: float = 1.0
    site_grid_spacing: float = 0.5
    site_output: Optional[str] = "water_density"
    site_cutoff: float = SITE_CUTOFF
    water_model: str = "TIP3P"
    scratch_dir: Optional[str] = None
    min_mean_score: float = MIN_MEAN_CONTACT_SCORE
    ignore_vdw_in_label: bool = False
    merge_types: bool = False

    def __post_init__(self):
        if self.water_mode not in ("clustered", "individual"):
            raise ValueError(
                "water_mode selection is invalid. Valid options are 'clustered' or 'individual'."
            )
        validate_stride_jobs(self.stride, self.n_jobs)
        if not 0.0 <= self.min_mean_score <= 1.0:
            raise ValueError(f"min_mean_score must be between 0 and 1, got {self.min_mean_score}")
        names = self.water_names or DEFAULT_WATER_NAMES
        object.__setattr__(self, "water_names", tuple(sorted({str(name) for name in names})))

    def replace(self, **changes) -> "AnalysisOptions":
        return dataclasses.replace(self, **changes)

    @property
    def clustered(self) -> bool:
        """Waters are replaced by density-grid sites."""
        return self.include_waters and self.water_mode == "clustered"

    @property
    def limits_waters_to_region(self) -> bool:
        return bool(self.include_waters and self.active_region and self.active_region_only)

    def region_selections(self, universe, ligand_selection: Optional[str] = None):
        """(water heavy atoms, H-bond atoms) of the active region, or (None, None) without one."""
        if not self.limits_waters_to_region:
            return None, None

        return active_region_selections(
            universe,
            self.active_region,
            self.active_region_radius,
            use_com=self.active_region_com,
            water_names=self.water_names,
            ligand_selection=ligand_selection,
        )

    def water_heavy_selection(
        self,
        universe,
        ligand_selection: Optional[str] = None,
        *,
        use_region: bool = True,
    ) -> Optional[str]:
        """Heavy atoms of the waters analyzed: the active region, or the water shell.

        None when waters are not included. Single structures pass
        ``use_region=False``: the active region applies to trajectories only.
        """
        if not self.include_waters:
            return None
        region, _ = self.region_selections(universe, ligand_selection) if use_region else (None, None)
        if region:
            return region
        shell = water_shell_clause(self.water_shell_radius, ligand_selection)
        return f"resname {' '.join(self.water_names)} and not name H*{shell}"

    def warn_unused(self, mode: str) -> None:
        """Warn about each changed option that cannot affect this analysis mode."""
        defaults = AnalysisOptions()
        for name in sorted(_unused_names(mode, self)):
            if getattr(self, name) != getattr(defaults, name):
                warnings.warn(f"{name} has no effect in {mode} analysis", UserWarning, stacklevel=4)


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


def _unused_names(mode: str, options: AnalysisOptions) -> set[str]:
    names: set[str] = set()
    include_waters = options.include_waters
    water_mode = options.water_mode
    active_region = options.active_region
    if mode == "single-frame":
        names.update({
            "fast", "stride", "n_jobs", "scratch_dir", "min_mean_score", "ignore_vdw_in_label",
            "merge_types", *_SITE_OPTIONS, *_REGION_OPTIONS,
        })
    elif mode == "detailed":
        # Detailed analysis keeps every contact it detects.
        names.add("min_mean_score")
        if not options.merge_types:
            # Without merging, each detailed row has one type.
            names.add("ignore_vdw_in_label")
        if water_mode != "clustered":
            # Detailed scratch files hold only the clustered-mode aligned trajectory.
            names.update({"scratch_dir", *_SITE_OPTIONS})
    else:
        # The fast path always keeps one row per residue pair.
        names.add("merge_types")
        if water_mode != "clustered":
            names.update(_SITE_OPTIONS)
    if not include_waters:
        # The active region limits waters only.
        names.update(_WATER_OPTIONS, _REGION_OPTIONS)
    if active_region and options.active_region_only:
        names.add("water_shell_radius")
    if not active_region:
        names.update({"active_region_radius", "active_region_com", "active_region_only"})
    return names
