"""Tests for spatial water-site conservation and commonality."""

import numpy as np
import pytest

from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint
from kinship.core.interaction_types import InteractionType
from kinship.watcon.conservation import (
    analyze_conservation,
    build_shared_sites,
    calculate_commonality,
    water_coordinates_from_interactions,
)


def water_contact(coordinate):
    return Interaction(
               Endpoint.from_residue('SER', 10, chain='A', part='sc'),
               Endpoint.from_residue('HOH', 500, chain='W', part='sc', water_info={'water_id': 500, 'coordinate': coordinate}),
               InteractionType.HBOND,
           )


def test_shared_sites_cluster_across_structures():
    coordinates = {
        "a": np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]]),
        "b": np.array([[0.2, 0, 0], [5.1, 0, 0], [5.2, 0, 0]]),
    }

    sites, assignments = build_shared_sites(coordinates, site_cutoff=0.5, min_samples=2)

    occupancies = sorted(site.occupancy for site in sites.values())
    assert occupancies == [1.0, 1.0]
    assert set(assignments) == {"a", "b"}


def test_alignment_transform_is_applied_before_site_clustering():
    coordinates = {
        "reference": np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]]),
        "shifted": np.array([[10.2, 0, 0], [15.1, 0, 0], [15.2, 0, 0]]),
    }
    transforms = {
        "shifted": (np.eye(3), np.array([-10, 0, 0])),
    }

    sites, _ = build_shared_sites(
        coordinates, site_cutoff=0.5, transforms=transforms, min_samples=2
    )

    assert len(sites) == 2
    centers = np.vstack([site.center for site in sites.values()])
    assert np.min(np.linalg.norm(centers - [0, 0, 0], axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers - [5, 0, 0], axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers - [10, 0, 0], axis=1)) > 1.0


def test_commonality_is_fraction_of_sites_occupied():
    coordinates = {
        "both": np.array([[0, 0, 0], [0.05, 0, 0], [5, 0, 0], [5.05, 0, 0]]),
        "one": np.array([[0.1, 0, 0], [0.15, 0, 0]]),
        "other": np.array([[5.1, 0, 0], [5.15, 0, 0]]),
    }
    sites, _ = build_shared_sites(coordinates, site_cutoff=0.5, min_samples=2)

    scores = calculate_commonality(
        coordinates, sites, site_cutoff=0.5, local_density_radius=None
    )

    assert len(sites) == 2
    assert scores["both"] == 1.0
    assert scores["one"] == 0.5
    assert scores["other"] == 0.5


def test_distant_waters_are_separate_sites_not_one_centroid():
    """HDBSCAN must not collapse all waters into one protein-core centroid."""
    coordinates = {
        "a": np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]]),
        "b": np.array([[0.2, 0, 0], [10.2, 0, 0], [20.2, 0, 0]]),
    }

    sites, _ = build_shared_sites(coordinates, site_cutoff=1.5, min_samples=2)

    assert len(sites) == 3
    centers = np.vstack([site.center for site in sites.values()])
    for expected in ([0, 0, 0], [10, 0, 0], [20, 0, 0]):
        assert np.min(np.linalg.norm(centers - expected, axis=1)) < 0.5


def test_conserved_residue_site_edge_requires_spatial_match():
    coordinates = {
        "a": np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]]),
        "b": np.array([[0.2, 0, 0], [5.1, 0, 0], [5.2, 0, 0]]),
    }
    interactions = {
        "a": [water_contact([0, 0, 0])],
        "b": [water_contact([0.2, 0, 0])],
    }

    result = analyze_conservation(
        coordinates,
        interactions,
        site_cutoff=0.5,
        min_conservation=0.75,
        local_density_radius=None,
        min_samples=2,
    )

    assert len(result.sites) == 2
    assert list(result.edge_conservation.values()) == [1.0]
    assert len(result.conserved_edges) == 1
    assert result.commonality["a"] == pytest.approx(1.0)
    assert len(result.edges_dataframe()) == 1


def test_conserved_edge_uses_endpoint_coordinate():
    """Contact analysis stores a water's position on the endpoint, not in its attributes."""

    def analyzed_water_contact(coordinate):
        return Interaction(
            Endpoint.from_residue("SER", 10, chain="A", part="sc"),
            Endpoint.from_residue(
                "HOH", 500, chain="W", water_info={"water_id": 500}, coordinate=tuple(coordinate)
            ),
            InteractionType.HBOND,
        )

    interactions = {
        "a": [analyzed_water_contact([0, 0, 0])],
        "b": [analyzed_water_contact([0.2, 0, 0])],
    }
    assert "coordinate" not in interactions["a"][0].endpoint2.attributes

    coordinates = water_coordinates_from_interactions(interactions)
    np.testing.assert_allclose(coordinates["a"], [[0, 0, 0]])
    np.testing.assert_allclose(coordinates["b"], [[0.2, 0, 0]])

    result = analyze_conservation(
        {
            "a": np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]]),
            "b": np.array([[0.2, 0, 0], [5.1, 0, 0], [5.2, 0, 0]]),
        },
        interactions,
        site_cutoff=0.5,
        min_conservation=0.75,
        local_density_radius=None,
        min_samples=2,
    )

    assert list(result.edge_conservation.values()) == [1.0]
    assert len(result.conserved_edges) == 1


def test_empty_conservation_input():
    result = analyze_conservation({})

    assert result.sites == {}
    assert result.commonality == {}
    assert result.conserved_edges == ()


def test_empty_result_dataframes_keep_their_columns():
    result = analyze_conservation({})

    sites = result.sites_dataframe()
    edges = result.edges_dataframe()
    commonality = result.commonality_dataframe()

    assert sites.empty and {"site_id", "center", "occupancy"} <= set(sites.columns)
    assert edges.empty and list(edges.columns) == ["edge", "conservation"]
    assert commonality.empty and list(commonality.columns) == ["structure", "commonality"]
    assert edges.sort_values("conservation", ascending=False).empty
    assert sites.sort_values("occupancy", ascending=False).empty


def _ca_water_pdb(path, ca_xyz, water_xyz, resid_start=1):
    lines = []
    waters = np.asarray(water_xyz, dtype=float).reshape(-1, 3)
    for index, xyz in enumerate(ca_xyz, start=1):
        x, y, z = xyz
        resid = resid_start + index - 1
        lines.append(
            f"ATOM  {index:5d}  CA  ALA A{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
        )
    for offset, xyz in enumerate(waters, start=1):
        serial = len(ca_xyz) + offset
        x, y, z = xyz
        lines.append(
            f"HETATM{serial:5d}  O   HOH W{offset:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O\n"
        )
    # Analysis requires a hydrogen. Keep it far from the CA atoms and waters.
    h_serial = len(ca_xyz) + len(waters) + 1
    hx, hy, hz = np.asarray(ca_xyz[0], dtype=float) + (0.0, 0.0, 40.0)
    lines.append(
        f"ATOM  {h_serial:5d}  H   ALA A{resid_start:4d}    "
        f"{hx:8.3f}{hy:8.3f}{hz:8.3f}  1.00  0.00           H\n"
    )
    path.write_text("".join(lines))


def test_superposition_maps_translated_water_onto_reference(tmp_path):
    from kinship.alignment.superposition import superpose
    from kinship.watcon.conservation import transform_coordinates

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.2, 0.0]])
    water = np.array([0.0, 2.0, 0.0])
    shift = np.array([12.0, -4.0, 3.0])
    reference = tmp_path / "ref.pdb"
    mobile = tmp_path / "mobile.pdb"
    _ca_water_pdb(reference, ca, water)
    _ca_water_pdb(mobile, ca + shift, water + shift)

    placed = superpose(str(reference), str(mobile))
    rotation, translation = placed.rotation, placed.translation
    aligned = transform_coordinates(water + shift, rotation, translation)

    np.testing.assert_allclose(aligned.reshape(3), water, atol=1e-4)


def test_watcon_auto_aligns_structures_before_clustering(tmp_path):
    from kinship.watcon.watcon_network import WatConNetwork

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.2, 0.0]])
    waters = np.array([[0.0, 2.0, 0.0], [0.15, 2.1, 0.0], [0.05, 1.9, 0.1]])
    shift = np.array([15.0, 0.0, 0.0])
    reference = tmp_path / "ref.pdb"
    mobile = tmp_path / "mobile.pdb"
    _ca_water_pdb(reference, ca, waters)
    _ca_water_pdb(mobile, ca + shift, waters + shift)

    watcon = WatConNetwork("align")
    watcon.add_structure("ref", topology=str(reference))
    watcon.add_structure("mobile", topology=str(mobile))
    result = watcon.analyze_spatial_conservation(min_samples=2)

    assert result.sites
    centers = np.vstack([site.center for site in result.sites.values()])
    assert np.min(np.linalg.norm(centers - waters.mean(axis=0), axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers - (waters.mean(axis=0) + shift), axis=1)) > 5
    assert all(site.occupancy == 1.0 for site in result.sites.values())


def test_spatial_site_conservation_superposes_kin_results(tmp_path):
    from kinship.kin import KINNetwork
    from kinship.watcon.watcon_network import WatConNetwork

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.2, 0.0]])
    waters = np.array([[0.0, 2.0, 0.0], [0.15, 2.1, 0.0], [0.05, 1.9, 0.1]])
    shift = np.array([15.0, 0.0, 0.0])
    reference = tmp_path / "ref.pdb"
    mobile = tmp_path / "mobile.pdb"
    _ca_water_pdb(reference, ca, waters)
    _ca_water_pdb(mobile, ca + shift, waters + shift)
    watcon = WatConNetwork("waters")
    watcon.add_structure("ref", topology=str(reference))
    watcon.add_structure("mobile", topology=str(mobile))

    kin = KINNetwork("family")
    for source_id, result in watcon.results.items():
        kin.add_result(source_id, result)
    conservation = kin.analyze_conservation(
        "spatial", coordinates_by_structure=watcon.water_coordinates, min_samples=2
    )

    sites = conservation.metadata["water_result"].sites
    centers = np.vstack([site.center for site in sites.values()])
    assert np.min(np.linalg.norm(centers - waters.mean(axis=0), axis=1)) < 0.5
    assert np.min(np.linalg.norm(centers - (waters.mean(axis=0) + shift), axis=1)) > 5
    assert all(site.occupancy == 1.0 for site in sites.values())


def test_analyzed_structures_give_conserved_water_edges(tmp_path):
    """Sites and residue-water edges from real contact analysis, in WatCon and KIN."""
    from kinship.kin import KINNetwork
    from kinship.watcon.watcon_network import WatConNetwork

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.2, 0.0]])
    waters = np.array([[0.0, 2.0, 0.0], [0.15, 2.1, 0.0], [0.05, 1.9, 0.1]])
    shift = np.array([15.0, 0.0, 0.0])
    reference = tmp_path / "ref.pdb"
    mobile = tmp_path / "mobile.pdb"
    _ca_water_pdb(reference, ca, waters)
    _ca_water_pdb(mobile, ca + shift, waters + shift)

    watcon = WatConNetwork("waters")
    watcon.add_structure("ref", topology=str(reference))
    watcon.add_structure("mobile", topology=str(mobile))
    result = watcon.analyze_spatial_conservation(min_samples=2, min_conservation=1.0)

    assert result.sites
    assert result.conserved_edges
    assert len(result.edges_dataframe()) == len(result.edge_conservation)

    kin = KINNetwork("family")
    for source_id, contacts in watcon.results.items():
        kin.add_result(source_id, contacts)
    conservation = kin.analyze_conservation("spatial", min_samples=2)

    assert conservation.metadata["water_result"].sites


def test_find_conserved_water_methods_take_spatial_options(tmp_path):
    from kinship.watcon.watcon_network import WatConNetwork

    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.2, 0.0]])
    waters = np.array([[0.0, 2.0, 0.0], [0.15, 2.1, 0.0], [0.05, 1.9, 0.1]])
    reference = tmp_path / "ref.pdb"
    mobile = tmp_path / "mobile.pdb"
    _ca_water_pdb(reference, ca, waters)
    _ca_water_pdb(mobile, ca, waters + 0.05)
    watcon = WatConNetwork("waters")
    watcon.add_structure("ref", topology=str(reference))
    watcon.add_structure("mobile", topology=str(mobile))

    # Six waters cannot form a site of the default ten: no sites, no error.
    assert watcon.find_conserved_water_sites(min_conservation=1.0) == {}
    assert watcon.find_conserved_water_interactions(min_conservation=1.0) == ()

    sites = watcon.find_conserved_water_sites(min_conservation=1.0, min_samples=2)
    edges = watcon.find_conserved_water_interactions(min_conservation=1.0, min_samples=2)
    assert sites
    assert all(site.occupancy == 1.0 for site in sites.values())
    assert edges
    assert watcon.find_conserved_interactions(min_conservation=1.0, min_samples=2) == edges
