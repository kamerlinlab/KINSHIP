"""Frozen settings for one fast trajectory analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kinship.contacts.constants import SITE_CUTOFF, WATER_CONTACT_ID_BASE

# Frozen in order to enforce that the same settings are used by all workers.
@dataclass(frozen=True)
class FastConfig:
    """Selections, scoring, and scratch paths shared by every worker."""

    first_res: int
    biggest_res: int
    include_waters: bool
    water_mode: str
    water_shell_radius: Optional[float]
    water_names: tuple
    min_sequence_separation: int
    scorer: object
    pipi_candidate_pairs: tuple
    catpi_candidate_pairs: tuple
    pipi_detector: object
    catpi_detector: object
    cluster_centers: dict
    hbond_pairs: frozenset
    protein_selection: Optional[str]
    water_selection: Optional[str]
    ligand_selection: Optional[str]
    ligand_chemistry: dict
    scratch_dir: str
    site_cutoff: float = SITE_CUTOFF
    water_id_base: int = WATER_CONTACT_ID_BASE
    verbose: bool = True
