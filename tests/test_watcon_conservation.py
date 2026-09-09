"""Tests for spatial water-site conservation and commonality."""

import numpy as np
import pytest

from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint
from kinship.contacts.interaction_types import InteractionType
from kinship.watcon.conservation import (
    analyze_conservation,
    build_shared_sites,
    calculate_commonality,
)


def water_contact(coordinate):
    return Interaction(
               Endpoint.from_residue('SER', 10, chain='A', part='sc'),
               Endpoint.from_residue('HOH', 500, chain='W', part='sc', water_info={'water_id': 500, 'coordinate': coordinate}),
               InteractionType.HBOND,
           )


def test_shared_sites_distinguish_shared_and_unique_locations():
    coordinates = {
        "a": np.array([[0, 0, 0], [5, 0, 0]]),
        "b": np.array([[0.2, 0, 0]]),
    }

    sites, assignments = build_shared_sites(coordinates, cutoff=0.5)

    occupancies = sorted(site.occupancy for site in sites.values())
    assert occupancies == [0.5, 1.0]
    assert len(assignments["a"]) == 2
    assert len(assignments["b"]) == 1


def test_alignment_transform_is_applied_before_site_clustering():
    coordinates = {
        "reference": np.array([[0, 0, 0]]),
        "shifted": np.array([[10, 0, 0]]),
    }
    transforms = {
        "shifted": (np.eye(3), np.array([-10, 0, 0])),
    }

    sites, _ = build_shared_sites(coordinates, cutoff=0.5, transforms=transforms)

    assert len(sites) == 1
    assert next(iter(sites.values())).occupancy == 1.0


def test_commonality_is_fraction_of_sites_occupied():
    coordinates = {
        "both": np.array([[0, 0, 0], [5, 0, 0]]),
        "one": np.array([[0.1, 0, 0]]),
    }
    sites, _ = build_shared_sites(coordinates, cutoff=0.5)

    scores = calculate_commonality(
        coordinates, sites, cutoff=0.5, local_density_radius=None
    )

    assert scores["both"] == 1.0
    assert scores["one"] == 0.5


def test_conserved_residue_site_edge_requires_spatial_match():
    coordinates = {
        "a": np.array([[0, 0, 0]]),
        "b": np.array([[0.2, 0, 0]]),
    }
    interactions = {
        "a": [water_contact([0, 0, 0])],
        "b": [water_contact([0.2, 0, 0])],
    }

    result = analyze_conservation(
        coordinates,
        interactions,
        cutoff=0.5,
        min_conservation=0.75,
        local_density_radius=None,
    )

    assert len(result.sites) == 1
    assert list(result.edge_conservation.values()) == [1.0]
    assert len(result.conserved_edges) == 1
    assert result.commonality["a"] == pytest.approx(1.0)
    assert len(result.edges_dataframe()) == 1


def test_empty_conservation_input():
    result = analyze_conservation({})

    assert result.sites == {}
    assert result.commonality == {}
    assert result.conserved_edges == ()
