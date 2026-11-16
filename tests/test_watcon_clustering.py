"""Tests for deterministic WatCon coordinate clustering."""

import numpy as np
import pytest
from MDAnalysis import Universe
from pathlib import Path

from kinship.water.clustering import cluster_sites, get_cluster_metadata
from kinship.water.coordinates import (
    assign_waters_to_sites,
    export_sites_to_pdb,
    extract_water_coordinates,
)


def test_assign_waters_to_nearest_sites_and_leave_noise():
    coordinates = np.array([[0.1, 0, 0], [4.9, 0, 0], [20, 0, 0]])
    centers = {10: np.array([0, 0, 0]), 20: np.array([5, 0, 0])}

    labels, returned_centers, metadata = assign_waters_to_sites(
        coordinates, centers, cutoff=0.5
    )

    np.testing.assert_array_equal(labels, [10, 20, -1])
    assert returned_centers.keys() == centers.keys()
    assert metadata[10]["size"] == 1


def test_dbscan_returns_structured_sites():
    coordinates = np.array(
        [
            [0, 0, 0], [0.1, 0, 0], [0, 0.1, 0],
            [5, 5, 5], [5.1, 5, 5], [5, 5.1, 5],
            [20, 20, 20],
        ]
    )
    frames = np.array([0, 1, 2, 0, 1, 2, 2])
    result = cluster_sites(
        coordinates,
        method="dbscan",
        eps=0.25,
        min_samples=2,
        frame_indices=frames,
    )

    assert len(result.sites) == 2
    assert list(result.assignments).count(-1) == 1
    assert all(site.occupancy == 1.0 for site in result.sites.values())
    assert len(result.to_dataframe()) == 2


def test_cluster_metadata_handles_zero_radius():
    metadata = get_cluster_metadata(
        np.array([[1.0, 2.0, 3.0]]),
        np.array([0]),
        {0: np.array([1.0, 2.0, 3.0])},
    )

    assert metadata[0]["radius"] == 0.0
    assert metadata[0]["density"] == 0.0


def test_cluster_method_validation():
    with pytest.raises(ValueError, match="method"):
        cluster_sites(np.array([[0, 0, 0]]), method="kmeans", min_samples=1)


def test_site_pdb_export(tmp_path):
    result = cluster_sites(
        np.array([[0, 0, 0], [0.1, 0, 0]]),
        method="dbscan",
        eps=0.5,
        min_samples=1,
    )
    output = tmp_path / "sites.pdb"

    export_sites_to_pdb(result.sites.values(), output)

    text = output.read_text()
    assert "WCL" in text
    assert text.startswith("HETATM")


def test_extract_coordinates_from_water_pdb():
    pdb = Path(__file__).parent / "waters.pdb"
    universe = Universe(pdb)

    coordinates, frames, water_ids = extract_water_coordinates(universe)

    assert coordinates.shape == (8, 3)
    assert set(frames) == {0}
    assert len(np.unique(water_ids)) == 8


@pytest.mark.parametrize("method", ["hdbscan", "optics"])
@pytest.mark.parametrize("n_waters", [1, 6])
def test_fewer_waters_than_min_samples_gives_no_sites(method, n_waters):
    coordinates = np.arange(n_waters * 3, dtype=float).reshape(n_waters, 3) * 0.1

    result = cluster_sites(coordinates, method=method, min_samples=10)

    assert result.sites == {}
    assert result.assignments.tolist() == [-1] * n_waters
