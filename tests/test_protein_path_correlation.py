"""Tests for motion-correlation edge lengths on protein path graphs."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from kinship.contacts.contact_analyzer import ContactAnalyzer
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


@pytest.mark.parametrize("method", ["pearson", "mi"])
def test_alignment_removes_rigid_body_motion(method):
    rng = np.random.default_rng(1)
    base = rng.normal(scale=5.0, size=(12, 3))
    frames = base[None] + rng.normal(scale=0.3, size=(300, 12, 3))
    rotations = Rotation.random(len(frames), random_state=2).as_matrix()
    moved = np.einsum("fij,faj->fai", rotations, frames) + rng.normal(scale=10, size=(300, 1, 3))
    expected = correlation_from_positions(frames, method=method)
    assert np.allclose(correlation_from_positions(moved, method=method), expected, atol=1e-6)


def test_correlation_needs_frames():
    with pytest.raises(ValueError, match="2 frames"):
        correlation_from_positions(np.zeros((1, 3, 3)))
    with pytest.raises(ValueError, match="7 frames"):
        correlation_from_positions(np.zeros((6, 3, 3)), method="mi")
    with pytest.raises(ValueError, match="method"):
        correlation_from_positions(np.zeros((10, 3, 3)), method="kraskov")


def test_mutual_information_counts_perpendicular_coupling():
    rng = np.random.default_rng(3)
    positions = rng.normal(size=(400, 3, 3))
    positions[:, 1, 0] = positions[:, 0, 1] + rng.normal(scale=0.1, size=400)
    pearson = correlation_from_positions(positions, align=False)
    mi = correlation_from_positions(positions, align=False, method="mi")

    assert abs(pearson[0, 1]) < 0.15
    assert mi[0, 1] > 0.8
    assert mi[0, 2] < 0.2
    assert np.allclose(np.diag(mi), 1.0)
    assert np.allclose(mi, mi.T)
    assert mi.min() >= 0.0 and mi.max() <= 1.0


def test_mutual_information_of_identical_motion_is_one():
    matrix = correlation_from_positions(_correlated_positions(), align=False, method="mi")
    assert matrix[0, 1] == pytest.approx(1.0)
    assert matrix[0, 2] == pytest.approx(1.0)
    assert matrix[0, 3] < 0.2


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


def test_from_structure_computes_contacts_and_reuses_trajectory(tmp_path, monkeypatch):
    trajectory = str(_multimodel_pdb(tmp_path / "frames.pdb"))
    calls = []

    def analyze(self, topology, traj=None, **kwargs):
        calls.append((type(self.scorer).__name__, topology, traj, kwargs))
        return [_contact(1, 3)]

    monkeypatch.setattr(ContactAnalyzer, "analyze", analyze)
    network = ProteinPathNetwork.from_structure(trajectory, trajectory=trajectory, stride=5)
    matrix = network.add_motion_correlation()

    assert calls == [("BinaryScorer", trajectory, trajectory, {"ligands": None, "stride": 5})]
    assert network.to_networkx().has_edge("ALA-1-A", "ALA-3-A")
    assert list(matrix.index) == NODES


def test_add_motion_correlation_requires_trajectory(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [])
    with pytest.raises(ValueError, match="trajectory"):
        network.add_motion_correlation()
