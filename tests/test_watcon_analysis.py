"""Tests for numerical WatCon graph analysis."""

import pandas as pd
import pytest

from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint
from kinship.contacts.interaction_types import InteractionType
from kinship.watcon.analysis import (
    classify_edge,
    connected_component_sizes,
    interaction_counts,
    network_summary,
    per_residue_hydration,
)
from kinship.watcon.watcon_network import WatConNetwork


def interaction(first, second, first_num, second_num, *, active=True, occupancy=1.0):
    return Interaction(
               Endpoint.from_residue(first, first_num, chain='A' if first not in {'HOH', 'WCL'} else 'W', part='sc'),
               Endpoint.from_residue(second, second_num, chain='A' if second not in {'HOH', 'WCL'} else 'W', part='sc'),
               InteractionType.HBOND,
               occupancy=occupancy,
               metadata={'active_region': active},
           )


@pytest.fixture
def water_interactions():
    return [
        interaction("SER", "HOH", 10, 501, occupancy=0.75),
        interaction("SER", "HOH", 10, 502, occupancy=0.5),
        interaction("HOH", "HOH", 501, 502, occupancy=0.5),
        interaction("ASP", "WCL", 20, 1001, active=False, occupancy=0.25),
    ]


def test_classify_individual_and_cluster_edges(water_interactions):
    assert classify_edge(water_interactions[0]) == "water-macromolecule"
    assert classify_edge(water_interactions[2]) == "water-water"
    assert classify_edge(water_interactions[3]) == "water-macromolecule"


def test_interaction_counts_support_active_selection(water_interactions):
    assert interaction_counts(water_interactions) == {
        "water-water": 1,
        "water-macromolecule": 3,
        "water-ligand": 0,
        "non-water": 0,
    }
    assert interaction_counts(water_interactions, "active_region") == {
        "water-water": 1,
        "water-macromolecule": 2,
        "water-ligand": 0,
        "non-water": 0,
    }


def test_per_residue_hydration_uses_frame_scores(water_interactions):
    scores = pd.DataFrame(
        {
            "ser-water-1": [1, 1, 0, 0],
            "ser-water-2": [0, 1, 1, 0],
            "water-water": [1, 0, 0, 0],
            "asp-site": [0, 0, 0, 1],
        }
    )
    result = per_residue_hydration(water_interactions, scores)

    assert result["SER-10-A"]["frames_hydrated"] == pytest.approx(0.75)
    assert result["SER-10-A"]["mean_simultaneous_waters"] == pytest.approx(1.0)
    assert result["SER-10-A"]["max_simultaneous_waters"] == 2
    assert result["ASP-20-A"]["frames_hydrated"] == pytest.approx(0.25)


def test_network_summary_has_original_watcon_metrics(water_interactions):
    summary = network_summary(water_interactions)

    assert summary.graph_density > 0
    assert summary.characteristic_path_length > 0
    assert summary.entropy >= 0
    assert summary.component_sizes == (3, 2)
    assert "SER-10-A" in summary.per_residue_hydration


def test_watcon_network_delegates_to_analysis(water_interactions):
    network = WatConNetwork("mock")
    network.add_structure("one", interactions=water_interactions)

    assert network.get_water_interaction_counts()["water-water"] == 1
    assert network.analyze()["component_sizes"] == (3, 2)
    assert connected_component_sizes(network.to_networkx()) == (3, 2)


def test_invalid_region_selection_is_rejected(water_interactions):
    with pytest.raises(ValueError, match="selection"):
        interaction_counts(water_interactions, "binding_site")
