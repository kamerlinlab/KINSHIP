"""Tests for motion-correlation edge lengths on protein path graphs."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from kinship.protein_path import ProteinPathNetwork, correlation_from_positions

from test_protein_path_network import CHAIN_BREAK_PDB, _contact, _pdb

NODES = ["ALA-1-A", "ALA-2-A", "ALA-3-A", "ALA-10-A"]


def _correlated_positions(n_frames=400, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], dtype=float)
    shared = rng.normal(size=(n_frames, 3))
    independent = rng.normal(size=(n_frames, 3))
    positions = np.repeat(base[None], n_frames, axis=0)
    positions[:, 0] += shared
    positions[:, 1] += shared
    positions[:, 2] -= shared
    positions[:, 3] += independent
    return positions


def test_correlation_signs_and_independence():
    matrix = correlation_from_positions(_correlated_positions(), align=False)
    assert matrix[0, 1] == pytest.approx(1.0)
    assert matrix[0, 2] == pytest.approx(-1.0)
    assert abs(matrix[0, 3]) < 0.15
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.allclose(matrix, matrix.T)


def test_alignment_removes_rigid_body_motion():
    rng = np.random.default_rng(1)
    base = rng.normal(scale=5.0, size=(12, 3))
    frames = base[None] + rng.normal(scale=0.3, size=(300, 12, 3))
    rotations = Rotation.random(len(frames), random_state=2).as_matrix()
    moved = np.einsum("fij,faj->fai", rotations, frames) + rng.normal(scale=10, size=(300, 1, 3))
    expected = correlation_from_positions(frames)
    assert np.allclose(correlation_from_positions(moved), expected, atol=1e-6)


def test_correlation_needs_frames():
    with pytest.raises(ValueError, match="two frames"):
        correlation_from_positions(np.zeros((1, 3, 3)))


def _matrix(overrides):
    frame = pd.DataFrame(np.ones((4, 4)), index=NODES, columns=NODES)
    for (left, right), value in overrides.items():
        frame.loc[left, right] = frame.loc[right, left] = value
    return frame


def test_edge_lengths_combine_occupancy_and_coupling(tmp_path):
    network = ProteinPathNetwork.from_structure(
        _pdb(tmp_path), [_contact(1, 3, occupancy=0.5)]
    )
    network.set_motion_correlation(
        _matrix({("ALA-1-A", "ALA-3-A"): -0.4, ("ALA-1-A", "ALA-2-A"): 0.5})
    )
    graph = network.to_networkx()
    assert graph["ALA-1-A"]["ALA-3-A"]["length"] == pytest.approx(1 - math.log(0.5 * 0.4))
    assert graph["ALA-1-A"]["ALA-2-A"]["length"] == pytest.approx(1 - math.log(0.5))
    assert graph["ALA-2-A"]["ALA-3-A"]["length"] == pytest.approx(1.0)

    network.set_motion_correlation(None)
    assert network.to_networkx()["ALA-1-A"]["ALA-3-A"]["length"] == pytest.approx(
        1 - math.log(0.5)
    )


def test_uncoupled_contact_is_bypassed(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    before = network.communication_profile([3], n_null=0)
    assert before.loc[before["node_id"] == "ALA-2-A", "betweenness_st"].iloc[0] == 0

    network.set_motion_correlation(_matrix({("ALA-1-A", "ALA-3-A"): 0.05}))
    after = network.communication_profile([3], n_null=0)
    assert after.loc[after["node_id"] == "ALA-2-A", "betweenness_st"].iloc[0] > 0


def test_set_motion_correlation_validates(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [])
    with pytest.raises(ValueError, match="matching index"):
        network.set_motion_correlation(pd.DataFrame([[1.0]], index=["a"], columns=["b"]))
    with pytest.raises(ValueError, match="shares no residues"):
        network.set_motion_correlation(pd.DataFrame([[1.0]], index=["X"], columns=["X"]))


def _multimodel_pdb(path, n_models=20, seed=0):
    rng = np.random.default_rng(seed)
    atoms = [line for line in CHAIN_BREAK_PDB.splitlines() if line.startswith(("ATOM", "HETATM"))]
    lines = []
    for model in range(1, n_models + 1):
        lines.append(f"MODEL     {model:4d}")
        for line in atoms:
            x, y, z = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            dx, dy, dz = rng.normal(scale=0.2, size=3)
            lines.append(f"{line[:30]}{x + dx:8.3f}{y + dy:8.3f}{z + dz:8.3f}{line[54:]}")
        lines.append("ENDMDL")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_add_motion_correlation_from_trajectory(tmp_path):
    trajectory = _multimodel_pdb(tmp_path / "frames.pdb")
    network = ProteinPathNetwork.from_structure(trajectory, [_contact(1, 3)])
    matrix = network.add_motion_correlation(str(trajectory))

    assert list(matrix.index) == NODES
    assert np.allclose(np.diag(matrix.to_numpy()), 1.0)
    assert network.metadata["motion_correlation"] is True
    graph = network.to_networkx()
    assert all("correlation" in data for _, _, data in graph.edges(data=True))
    assert all(data["length"] >= 1.0 for _, _, data in graph.edges(data=True))
