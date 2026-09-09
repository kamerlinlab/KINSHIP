"""Tests for two-angle water geometry analysis."""

import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint
from kinship.contacts.interaction_types import InteractionType
from kinship.watcon.geometry import (
    angle_degrees,
    classify_water_geometry,
    cluster_angle_pairs,
)


def geometry_interaction():
    return Interaction(
               Endpoint.from_residue('SER', 10, chain='A', part='sc', water_info={'coordinate': [1, 0, 0]}),
               Endpoint.from_residue('HOH', 501, chain='W', part='sc', water_info={'water_id': 501, 'coordinate': [0, 0, 0]}),
               InteractionType.HBOND,
           )


def test_known_angles():
    assert angle_degrees([1, 0, 0], [0, 0, 0], [2, 0, 0]) == pytest.approx(0)
    assert angle_degrees([1, 0, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(90)
    assert angle_degrees([1, 0, 0], [0, 0, 0], [-1, 0, 0]) == pytest.approx(180)


def test_two_reference_geometry_returns_structured_dataframe():
    result = classify_water_geometry(
        [geometry_interaction()],
        reference1=np.array([2, 0, 0]),
        reference2=np.array([0, 1, 0]),
        structure_id="mock",
    )

    assert result.loc[0, "angle_1"] == pytest.approx(0)
    assert result.loc[0, "angle_2"] == pytest.approx(90)
    assert result.loc[0, "residue"] == "SER-10-A"
    assert result.loc[0, "water_id"] == 501


def test_identical_references_are_rejected():
    with pytest.raises(ValueError, match="distinct"):
        classify_water_geometry(
            [geometry_interaction()],
            np.zeros(3),
            np.zeros(3),
        )


def test_angle_pairs_are_clustered_per_residue():
    values = pd.DataFrame(
        {
            "residue": ["SER-10-A"] * 3 + ["ASP-20-A"] * 3,
            "angle_1": [10, 11, 9, 90, 91, 89],
            "angle_2": [20, 21, 19, 100, 101, 99],
        }
    )

    clusters = cluster_angle_pairs(values, eps=5, min_samples=2)

    assert len(clusters) == 2
    assert set(clusters["count"]) == {3}
    assert set(clusters["frequency"]) == {1.0}


def test_missing_coordinates_are_reported():
    interaction = geometry_interaction()
    interaction.endpoint2 = replace(
        interaction.endpoint2,
        coordinate=None,
        attributes={},
    )

    with pytest.raises(ValueError, match="coordinate"):
        classify_water_geometry([interaction], [1, 0, 0], [0, 1, 0])
