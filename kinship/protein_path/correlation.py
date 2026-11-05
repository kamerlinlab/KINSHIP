"""Residue motion coupling for path-graph edge lengths.

``dr`` is the displacement of one atom per residue (Cα by default) from its
mean position after every frame is superposed onto the average structure.

- ``"pearson"``: ``C_ij = <dr_i . dr_j> / sqrt(<|dr_i|^2> <|dr_j|^2>)``, the
  cross-correlation used by WISP and the Shortest Path Map. Edges use
  ``|C_ij|`` so correlated and anticorrelated motion both count as coupling.
  Motion along perpendicular directions scores zero.
- ``"mi"``: generalized correlation (Lange & Grubmüller, 2006) from Gaussian
  mutual information, ``I_ij = ½ ln(det Σ_i det Σ_j / det Σ_ij)`` with 3×3 and
  6×6 displacement covariances, mapped to ``r_ij = sqrt(1 - exp(-2 I_ij / 3))``
  in [0, 1]. It counts coupling in any direction.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from MDAnalysis import Universe

from kinship.preparation.prep_topology import assign_chain_ids, needs_chain_assignment
from kinship.protein_path.topology import named_ligand_residues, protein_residues, residue_node_id

ALIGN_ITERATIONS = 3
MOTION_METHODS = ("pearson", "mi")
MI_MIN_FRAMES = 7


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


def _pearson(covariance: np.ndarray) -> np.ndarray:
    """Pearson correlation from the ``(N, 3, N, 3)`` displacement covariance."""
    inner = np.einsum("ikjk->ij", covariance)
    scale = np.sqrt(np.diag(inner))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = inner / np.outer(scale, scale)
    return np.clip(np.nan_to_num(correlation, nan=0.0), -1.0, 1.0)


def _generalized_correlation(covariance: np.ndarray) -> np.ndarray:
    """Gaussian mutual information mapped to [0, 1] (Lange & Grubmüller, 2006)."""
    n_atoms = covariance.shape[0]
    index = np.arange(n_atoms)
    blocks = covariance[index, :, index, :]
    _, single = np.linalg.slogdet(blocks)
    mutual = np.empty((n_atoms, n_atoms))
    joint = np.empty((n_atoms, 6, 6))
    for i in range(n_atoms):
        joint[:, :3, :3] = blocks[i]
        joint[:, 3:, 3:] = blocks
        joint[:, :3, 3:] = covariance[i].transpose(1, 0, 2)
        joint[:, 3:, :3] = joint[:, :3, 3:].transpose(0, 2, 1)
        _, pair = np.linalg.slogdet(joint)
        mutual[i] = 0.5 * (single[i] + single - pair)
    with np.errstate(invalid="ignore", over="ignore"):
        coupling = np.sqrt(1.0 - np.exp(-2.0 * np.clip(mutual, 0.0, None) / 3.0))
    return np.nan_to_num(coupling, nan=0.0)


def correlation_from_positions(
    positions: np.ndarray, *, align: bool = True, method: str = "pearson"
) -> np.ndarray:
    """Residue coupling matrix from ``(frames, atoms, 3)`` positions."""
    if method not in MOTION_METHODS:
        raise ValueError(f"method must be one of {MOTION_METHODS}")
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("positions must have shape (frames, atoms, 3)")
    n_frames, n_atoms, _ = positions.shape
    min_frames = MI_MIN_FRAMES if method == "mi" else 2
    if n_frames < min_frames:
        raise ValueError(f"At least {min_frames} frames are needed for method {method!r}")
    if align:
        positions = superpose_frames(positions)
    displacement = (positions - positions.mean(axis=0)).reshape(n_frames, 3 * n_atoms)
    covariance = (displacement.T @ displacement / n_frames).reshape(n_atoms, 3, n_atoms, 3)
    if method == "mi":
        matrix = _generalized_correlation(covariance)
    else:
        matrix = _pearson(covariance)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def _residue_atoms(residues, selection: str):
    atoms, kept = [], []
    for residue in residues:
        chosen = residue.atoms.select_atoms(selection)
        if len(chosen):
            atoms.append(chosen[0].index)
            kept.append(residue)
    return atoms, kept


def _heavy_atoms(residue):
    heavy = residue.atoms.select_atoms("not name H*")
    return heavy if len(heavy) else residue.atoms


def residue_motion_correlation(
    topology: Union[str, Path],
    trajectory: Union[str, Path, List[str]],
    *,
    selection: str = "name CA",
    stride: int = 1,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    align: bool = True,
    method: str = "pearson",
    ligands=None,
) -> pd.DataFrame:
    """Residue × residue motion coupling indexed by path-graph node ids.

    One atom per protein residue is tracked (``selection``, Cα by default);
    residues without a matching atom are left out. Each ligand named by
    ``ligands`` is tracked by the center of its heavy atoms. ``method`` is
    ``"pearson"`` or ``"mi"`` (see the module docstring).
    """
    universe = Universe(str(topology), trajectory)
    if needs_chain_assignment(universe):
        assign_chain_ids(universe)
    indices, residues = _residue_atoms(protein_residues(universe), selection)
    if not indices:
        raise ValueError(f"No protein atoms match selection {selection!r}")
    atoms = universe.atoms[indices]
    ligand_residues = list(named_ligand_residues(universe, ligands)) if ligands else []
    ligand_atoms = [_heavy_atoms(residue) for residue in ligand_residues]
    positions = np.array([
        np.vstack([atoms.positions] + [group.center_of_geometry()[None, :] for group in ligand_atoms])
        for _ in universe.trajectory[start:stop:stride]
    ])
    labels = [residue_node_id(residue) for residue in residues + ligand_residues]
    matrix = correlation_from_positions(positions, align=align, method=method)
    return pd.DataFrame(matrix, index=labels, columns=labels)
