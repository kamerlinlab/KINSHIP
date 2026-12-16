"""Tests for numerical WatCon graph analysis."""

import pandas as pd
import pytest

from kinship.core.interaction import Interaction
from kinship.core.endpoints import Endpoint
from kinship.core.interaction_types import InteractionType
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


def _importance_network(target_values, target_type):
    """A WatCon trajectory with one water contact and one protein contact that track the target."""
    import numpy as np

    from kinship.core.contact_result import ContactResult

    water = Interaction(
        Endpoint.from_residue("SER", 10, chain="A"),
        Endpoint.from_residue("HOH", 500, chain="W", water_info={"water_id": 500}),
        InteractionType.HBOND,
    )
    protein = Interaction(
        Endpoint.from_residue("LYS", 20, chain="A"),
        Endpoint.from_residue("ASP", 30, chain="A"),
        InteractionType.SALT_BRIDGE,
    )
    pattern = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    scores = pd.DataFrame({water.key.to_token(): pattern, protein.key.to_token(): pattern})
    network = WatConNetwork()
    network.add_result("trajectory", ContactResult([water, protein], scores))
    network.trajectory_target_values = np.asarray(target_values)
    network.trajectory_target_type = target_type
    return network, water.key.to_token(), protein.key.to_token()


@pytest.mark.parametrize("method", ["mutual_info", "correlation"])
def test_water_importance_ranks_water_contacts_only(method):
    network, water, protein = _importance_network([0.1, 0.2, 0.1, 0.9, 1.0, 0.8], "continuous")

    scores = network.calculate_water_importance_scores(method=method)

    assert list(scores) == [water]
    assert protein not in scores
    assert network.regression_analyzer is not None


def test_water_importance_with_two_states():
    network, water, protein = _importance_network(["open"] * 3 + ["closed"] * 3, "categorical")

    scores = network.calculate_water_importance_scores()

    assert list(scores) == [water]
    assert scores[water] > 0.5          # present in one state only
    assert network.classification_analyzer is not None
    assert network.regression_analyzer is None


def test_water_importance_with_three_states_is_rejected():
    network, _, _ = _importance_network(["a", "a", "b", "b", "c", "c"], "categorical")

    with pytest.raises(ValueError, match="exactly two classes"):
        network.calculate_water_importance_scores()


def test_water_importance_spheres_follow_water_contacts(tmp_path):
    network, _, _ = _importance_network([0.1, 0.2, 0.1, 0.9, 1.0, 0.8], "continuous")
    network.calculate_water_importance_scores(method="correlation")

    paths = network.visualize(str(tmp_path / "waters.pml"))

    names = sorted(path.name for path in paths)
    assert names == ["waters_watcon_importance_interactions.pml", "waters_watcon_importance_residues.pml"]
    spheres = (tmp_path / "visualization" / "waters_watcon_importance_residues.pml").read_text()
    assert "resi 500" in spheres and "resi 10" in spheres
    assert "resi 20" not in spheres and "resi 30" not in spheres
