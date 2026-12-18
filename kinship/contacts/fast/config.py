"""Frozen settings for one fast trajectory analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kinship.contacts.options import AnalysisOptions


# Frozen in order to enforce that the same settings are used by all workers.
@dataclass(frozen=True)
class FastConfig:
    """The analyze() options plus what the parent worked out for every worker."""

    options: AnalysisOptions
    biggest_res: int
    min_sequence_separation: int
    scorer: object
    pipi_candidate_pairs: tuple
    catpi_candidate_pairs: tuple
    pipi_detector: object
    catpi_detector: object
    metal_detector: object
    halogen_detector: object
    # Residue numbers of named ligands with metal atoms and with halogen-bond donors.
    metal_ligands: frozenset
    halogen_ligands: frozenset
    cluster_centers: dict
    hbond_pairs: frozenset
    # (hydrophobic, salt bridge) cutoffs in Å for the per-frame atom-role checks.
    role_cutoffs: tuple
    # Heavy atoms of the analyzed waters (active region or shell); None without waters.
    water_selection: Optional[str]
    ligand_selection: Optional[str]
    ligand_chemistry: dict
    run_dir: str
