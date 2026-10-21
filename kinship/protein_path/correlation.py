"""Residue motion correlation (DCCM) for path-graph edge lengths.

``C_ij = <dr_i . dr_j> / sqrt(<|dr_i|^2> <|dr_j|^2>)`` where ``dr`` is the
displacement of one atom per residue (Cα by default) from its mean position
after every frame is superposed onto the average structure. This is the
Pearson cross-correlation used by WISP and the Shortest Path Map; edges then
use ``|C_ij|`` so correlated and anticorrelated motion both count as coupling.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from MDAnalysis import Universe

from kinship.preparation.prep_topology import assign_chain_ids, needs_chain_assignment
from kinship.protein_path.topology import protein_residues, residue_node_id

ALIGN_ITERATIONS = 3


def _kabsch(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate centered ``mobile`` onto centered ``reference`` (least squares)."""
    covariance = mobile.T @ reference
    left, _, right = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(left @ right))
    correction = np.diag([1.0, 1.0, sign])
    return mobile @ (left @ correction @ right)


def superpose_frames(positions: np.ndarray, iterations: int = ALIGN_ITERATIONS) -> np.ndarray:
    """Remove translation and rotation by aligning frames to their average."""
    centered = positions - positions.mean(axis=1, keepdims=True)
    reference = centered[0]
    aligned = centered
    for _ in range(iterations):
        aligned = np.stack([_kabsch(frame, reference) for frame in centered])
        reference = aligned.mean(axis=0)
    return aligned


def correlation_from_positions(positions: np.ndarray, *, align: bool = True) -> np.ndarray:
    """Pearson cross-correlation matrix from ``(frames, atoms, 3)`` positions."""
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("positions must have shape (frames, atoms, 3)")
    if positions.shape[0] < 2:
        raise ValueError("At least two frames are needed for motion correlation")
    if align:
        positions = superpose_frames(positions)
    displacement = positions - positions.mean(axis=0)
    covariance = np.einsum("fik,fjk->ij", displacement, displacement) / len(positions)
    scale = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / np.outer(scale, scale)
    correlation = np.nan_to_num(correlation, nan=0.0)
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def _residue_atoms(residues, selection: str):
    atoms, kept = [], []
    for residue in residues:
        chosen = residue.atoms.select_atoms(selection)
        if len(chosen):
            atoms.append(chosen[0].index)
            kept.append(residue)
    return atoms, kept


def residue_motion_correlation(
    topology: Union[str, Path],
    trajectory: Union[str, Path, List[str]],
    *,
    selection: str = "name CA",
    stride: int = 1,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    align: bool = True,
) -> pd.DataFrame:
    """Residue × residue motion correlation indexed by path-graph node ids.

    One atom per protein residue is tracked (``selection``, Cα by default);
    residues without a matching atom are left out.
    """
    universe = Universe(str(topology), trajectory)
    if needs_chain_assignment(universe):
        assign_chain_ids(universe)
    indices, residues = _residue_atoms(protein_residues(universe), selection)
    if not indices:
        raise ValueError(f"No protein atoms match selection {selection!r}")
    atoms = universe.atoms[indices]
    positions = np.array(
        [atoms.positions.copy() for _ in universe.trajectory[start:stop:stride]]
    )
    labels = [residue_node_id(residue) for residue in residues]
    matrix = correlation_from_positions(positions, align=align)
    return pd.DataFrame(matrix, index=labels, columns=labels)
