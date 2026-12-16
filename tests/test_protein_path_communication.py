"""Tests for distance-weighted source→sink betweenness."""

import math
import random

import networkx as nx
import numpy as np
import pytest

from kinship.protein_path import (
    ProteinPathNetwork,
    distal_paths,
    representative_pair_paths,
    sink_communication_profile,
    traffic_paths,
)
from kinship.protein_path.communication import _Engine, _null_sink_sets
from kinship.protein_path.graph import contact_length

from test_protein_path_network import _contact, _pdb


def _score(profile, node, column="betweenness_st"):
    return profile.loc[profile["node_id"] == node, column].iloc[0]


def test_chain_scores_match_hand_computation():
    graph = nx.path_graph(["a", "b", "c", "T"])
    profile = sink_communication_profile(graph, ["T"], n_null=0)

    # d(a,b,c) = 3,2,1 → w = 1, 2/3, 1/3; total pair weight = 2.
    assert _score(profile, "a", "source_weight") == pytest.approx(1.0)
    assert _score(profile, "b", "source_weight") == pytest.approx(2 / 3)
    assert _score(profile, "a") == pytest.approx(0.0)
    assert _score(profile, "b") == pytest.approx(1.0 / 2)
    assert _score(profile, "c") == pytest.approx((1.0 + 2 / 3) / 2)
    assert _score(profile, "T", "role") == "sink"


def test_tied_geodesics_split_credit():
    graph = nx.Graph([("s", "x"), ("s", "y"), ("x", "T"), ("y", "T")])
    profile = sink_communication_profile(graph, ["T"], n_null=0)
    # Only s routes through x or y, half each; total = 1 + 0.5 + 0.5.
    assert _score(profile, "x") == pytest.approx(0.25)
    assert _score(profile, "y") == pytest.approx(0.25)


def test_unit_weights_match_networkx_subset_betweenness():
    rng = random.Random(0)
    graph = nx.connected_watts_strogatz_graph(40, 4, 0.2, seed=1)
    for left, right in graph.edges:
        graph[left][right]["length"] = contact_length(rng.uniform(0.05, 1.0))
    sinks = [0, 1, 2]
    sources = [node for node in graph if node not in sinks]
    for weighted in (False, True):
        engine = _Engine(graph, weighted)
        sink_index = [engine.index[node] for node in sinks]
        ones = np.ones(len(engine.nodes))
        ones[sink_index] = 0.0
        ours = engine.betweenness(sink_index, ones) * len(sources) * len(sinks)
        expected = nx.betweenness_centrality_subset(
            graph, sources, sinks, normalized=False, weight="length" if weighted else None
        )
        for node in graph:
            # networkx halves undirected subset scores.
            assert ours[engine.index[node]] == pytest.approx(2 * expected[node], abs=1e-9)


def test_contact_length_penalizes_weak_contacts():
    assert contact_length(1.0) == pytest.approx(1.0)
    assert contact_length(0.1) == pytest.approx(1.0 - math.log(0.1))
    assert math.isfinite(contact_length(0.0))


def test_weak_shortcut_is_bypassed_only_when_weighted(tmp_path):
    network = ProteinPathNetwork.from_structure(
        _pdb(tmp_path), [_contact(1, 3, occupancy=0.1)]
    )
    weighted = network.communication_profile([3], n_null=0)
    unweighted = network.communication_profile([3], n_null=0, weighted=False)

    assert _score(weighted, "ALA-2-A") > 0
    assert _score(unweighted, "ALA-2-A") == pytest.approx(0.0)
    assert math.isinf(_score(weighted, "ALA-10-A", "dist_to_sink"))
    assert _score(weighted, "ALA-10-A", "source_weight") == 0.0


def test_full_graph_is_scored_not_seed_subgraph(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    profile = network.communication_profile([3], n_null=0)
    assert set(profile["node_id"]) == set(network.to_networkx().nodes)


def test_null_is_reproducible_and_flags_site_specific_gateways():
    # On a grid with a corner sink, the two corner neighbors carry half of all
    # source→sink traffic; for random sink positions they carry little.
    graph = nx.relabel_nodes(
        nx.grid_2d_graph(7, 7), lambda node: f"{node[0]}_{node[1]}"
    )
    first = sink_communication_profile(graph, ["0_0"], n_null=100, seed=7)
    second = sink_communication_profile(graph, ["0_0"], n_null=100, seed=7)
    assert first["p"].tolist() == second["p"].tolist()
    assert first["excess"].tolist() == second["excess"].tolist()
    assert ((first["p"] > 0) & (first["p"] <= 1)).all()
    assert "z" not in first.columns
    for gateway in ("0_1", "1_0"):
        # Just under 1/2: the gateway's own traffic does not pass through itself.
        assert _score(first, gateway) == pytest.approx(0.5, abs=0.01)
        assert _score(first, gateway, "p") < 0.05
        assert _score(first, gateway, "excess") > 0.3
        assert _score(first, gateway, "role") == "bottleneck"
    assert _score(first, "6_6", "role") == "other"
    assert np.allclose(first["null_median"] + first["excess"], first["betweenness_st"])

    compact = sink_communication_profile(
        graph, ["0_0"], n_null=20, null="compact", seed=7
    )
    assert compact["p"].notna().all()


def test_null_median_is_median_over_the_same_random_sink_sets():
    graph = nx.relabel_nodes(
        nx.grid_2d_graph(5, 5), lambda node: f"{node[0]}_{node[1]}"
    )
    profile = sink_communication_profile(graph, ["0_0", "0_1"], n_null=30, seed=3)
    engine = _Engine(graph, True)
    sinks = sorted(engine.index[node] for node in ("0_0", "0_1"))
    null_sets = _null_sink_sets(engine, sinks, 30, "random", random.Random(3))
    samples = np.vstack(
        [engine.betweenness(subset, engine.source_weights(subset)[1]) for subset in null_sets]
    )
    observed = engine.betweenness(sinks, engine.source_weights(sinks)[1])
    for node, index in engine.index.items():
        assert _score(profile, node, "null_median") == pytest.approx(np.median(samples[:, index]))
        assert _score(profile, node, "excess") == pytest.approx(
            observed[index] - np.median(samples[:, index])
        )


def test_excess_separates_site_gateway_from_generic_conduit():
    # Two cliques joined through bridge C; the sink T hangs off one clique
    # through G. C carries much of the traffic to T but as much to any site;
    # G carries almost all of it and little to random sites.
    graph = nx.Graph()
    for prefix in "ab":
        graph.add_edges_from(nx.complete_graph([f"{prefix}{i}" for i in range(5)]).edges)
    graph.add_edges_from([("a0", "C"), ("C", "b0"), ("a1", "G"), ("G", "T")])
    profile = sink_communication_profile(graph, ["T"], n_null=200, seed=0)

    assert _score(profile, "C") > 0.5
    assert _score(profile, "C", "null_median") > 0.5
    assert abs(_score(profile, "C", "excess")) < 0.15
    assert _score(profile, "C", "role") == "other"
    assert _score(profile, "G", "excess") > 0.7
    assert _score(profile, "G", "role") == "bottleneck"


def test_null_columns_are_nan_without_null():
    profile = sink_communication_profile(nx.path_graph(["a", "b", "T"]), ["T"], n_null=0)
    for column in ("null_median", "excess", "p"):
        assert profile[column].isna().all()


def test_distal_paths_start_distal_and_follow_dominant_route():
    # s reaches T via x or y equally; z feeds extra traffic through y,
    # so the drawn s→T path should go through y.
    graph = nx.Graph(
        [("s", "x"), ("s", "y"), ("x", "T"), ("y", "T"), ("z", "w"), ("w", "y")]
    )
    profile = sink_communication_profile(graph, ["T"], n_null=0)
    labeled = distal_paths(graph, profile, ["T"], top_n=2)
    paths = [path for _, path in labeled]
    assert paths[0] == ["z", "w", "y", "T"]
    assert ["s", "y", "T"] in paths
    assert all(path[-1] == "T" for path in paths)


def test_errors_on_bad_inputs():
    graph = nx.path_graph(["a", "b"])
    with pytest.raises(ValueError, match="No sink"):
        sink_communication_profile(graph, ["missing"], n_null=0)
    with pytest.raises(ValueError, match="null must be"):
        sink_communication_profile(graph, ["a"], null="shuffle")


def test_visualize_with_sinks(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    network.visualize(str(tmp_path / "site.pml"), sinks=[3], top_n=5)
    viz = tmp_path / "visualization"
    paths = (viz / "site_communication_interactions.pml").read_text()
    spheres = (viz / "site_betweenness_st_residues.pml").read_text()
    assert (viz / "site_contact_degree_residues.pml").exists()
    assert not (viz / "site_excess_residues.pml").exists()
    assert "path_0001" in paths
    assert "traffic:" in paths
    assert "path_mode='traffic'" in paths
    assert spheres.startswith("# Score: Protein-path source-to-sink betweenness")
    assert network.communication_paths([3])[0][-1] == "ALA-3-A"


def test_visualize_writes_excess_spheres_with_null_profile(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    profile = network.communication_profile([3], n_null=20, seed=0)
    network.visualize(str(tmp_path / "site.pml"), sinks=[3], profile=profile)
    spheres = (tmp_path / "visualization" / "site_excess_residues.pml").read_text()
    assert spheres.startswith("# Score: Protein-path source-to-sink betweenness minus")
    assert "set sphere_scale" in spheres


def _near_tie_graph():
    # s→x→T has length 2.0; s→y→T has length 2.05.
    graph = nx.Graph()
    graph.add_edge("s", "x", length=1.0)
    graph.add_edge("x", "T", length=1.0)
    graph.add_edge("s", "y", length=1.0)
    graph.add_edge("y", "T", length=1.05)
    return graph


def test_tolerance_credits_near_optimal_paths():
    graph = _near_tie_graph()
    exact = sink_communication_profile(graph, ["T"], n_null=0)
    near = sink_communication_profile(graph, ["T"], n_null=0, tolerance=0.1)
    assert _score(exact, "y") == pytest.approx(0.0)
    assert _score(near, "x") == pytest.approx(_score(near, "y"))
    assert _score(near, "y") > 0
    # Distances, and so source weights, still use true shortest paths.
    for node in graph:
        assert _score(near, node, "dist_to_sink") == _score(exact, node, "dist_to_sink")


def _dag_paths(dag, node):
    if not dag.preds[node]:
        return [[node]]
    return [path + [node] for pred in dag.preds[node] for path in _dag_paths(dag, pred)]


def test_tolerance_dag_bounds_path_excess_and_keeps_geodesics():
    rng = random.Random(3)
    graph = nx.connected_watts_strogatz_graph(14, 4, 0.3, seed=4)
    for left, right in graph.edges:
        graph[left][right]["length"] = 1.0 + rng.random()
    tolerance = 0.3
    engine = _Engine(graph, True, tolerance)
    source = engine.index[0]
    dag = engine.dags[source]
    for target in range(1, len(engine.nodes)):
        paths = _dag_paths(dag, target)
        assert dag.sigma[target] == len(paths)
        for path in paths:
            assert path[0] == source
            length = sum(
                graph[engine.nodes[a]][engine.nodes[b]]["length"] for a, b in zip(path, path[1:])
            )
            hops = len(path) - 1
            assert length <= dag.dist[target] + hops * tolerance + 1e-9
        found = {tuple(engine.nodes[i] for i in path) for path in paths}
        for geodesic in nx.all_shortest_paths(graph, 0, engine.nodes[target], weight="length"):
            assert tuple(geodesic) in found


def test_tolerance_validation_and_unweighted_noop():
    graph = _near_tie_graph()
    with pytest.raises(ValueError, match="shortest edge"):
        sink_communication_profile(graph, ["T"], n_null=0, tolerance=1.0)
    with pytest.raises(ValueError, match=">= 0"):
        sink_communication_profile(graph, ["T"], n_null=0, tolerance=-0.1)
    plain = sink_communication_profile(graph, ["T"], n_null=0, weighted=False)
    loose = sink_communication_profile(graph, ["T"], n_null=0, weighted=False, tolerance=0.5)
    assert plain["betweenness_st"].tolist() == loose["betweenness_st"].tolist()


def test_network_passes_tolerance(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3, occupancy=0.9)])
    # 1→3 direct: 1 - ln 0.9 ≈ 1.105; via 2: 2.0. Not near-tied at 0.5.
    exact = network.communication_profile([3], n_null=0)
    near = network.communication_profile([3], n_null=0, tolerance=0.5)
    assert _score(exact, "ALA-2-A") == pytest.approx(0.0)
    assert _score(near, "ALA-2-A") == pytest.approx(0.0)
    assert network.communication_paths([3], tolerance=0.5)[0][-1] == "ALA-3-A"
    network.visualize(str(tmp_path / "tol.pml"), sinks=[3], tolerance=0.5)


def test_visualize_colors_spheres_by_role(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    profile = network.communication_profile([3], n_null=0)
    profile.loc[profile["node_id"] == "ALA-2-A", "role"] = "bottleneck"
    profile.loc[profile["node_id"] == "ALA-1-A", "role"] = "hub_bottleneck"
    network.visualize(str(tmp_path / "roles.pml"), sinks=[3], profile=profile)

    viz = tmp_path / "visualization"
    for name in ("roles_betweenness_st_residues.pml", "roles_contact_degree_residues.pml"):
        spheres = (viz / name).read_text()
        assert "# Sphere colors: hub_bottleneck = #e76f51, bottleneck = #6a3d9a" in spheres
        assert "set_color hub_bottleneck_color, [0.906, 0.435, 0.318]" in spheres
        assert "set sphere_color, sink_color, resi 3 and chain A and resn ALA and name CA" in spheres
        assert "set sphere_color, bottleneck_color, resi 2 and chain A and resn ALA and name CA" in spheres
        assert "set sphere_color, hub_bottleneck_color, resi 1 and chain A and resn ALA and name CA" in spheres
        assert "set sphere_color, other_color, resi 10 and chain A" in spheres
        assert "sele sink_residues, (resi 3 and chain A" in spheres
        assert "sele bottleneck_residues" in spheres


def test_sphere_selections_keep_chains(tmp_path):
    from kinship.visualization.pymol_export import export_residue_spheres_to_pymol

    output = tmp_path / "chains.pml"
    export_residue_spheres_to_pymol(
        {"ALA-180-A": 1.0, "ALA-180-B": 0.0},
        str(output),
        categories={"ALA-180-A": "hub", "ALA-180-B": "other"},
        category_colors={"hub": "blue", "other": "gray70"},
    )
    text = output.read_text()
    assert "set sphere_color, blue, resi 180 and chain A and resn ALA and name CA" in text
    assert "set sphere_color, gray70, resi 180 and chain B and resn ALA and name CA" in text


def test_sinks_always_visible_and_excluded_from_scale(tmp_path):
    from kinship.protein_path.communication import SINK_SPHERE_SCALE
    from kinship.visualization.pymol_export import export_residue_spheres_to_pymol

    output = tmp_path / "sinks.pml"
    export_residue_spheres_to_pymol(
        {"ALA-1-A": 0.2, "ALA-2-A": 0.4, "ALA-3-A": 0.0, "ALA-4-A": 9.0},
        str(output),
        categories={"ALA-3-A": "sink", "ALA-4-A": "sink"},
        category_scales={"sink": SINK_SPHERE_SCALE},
    )
    text = output.read_text()
    scale = f"{SINK_SPHERE_SCALE:.4f}"
    # Low- and high-scoring sinks both get the fixed size...
    assert f"set sphere_scale, {scale}, resi 3 and chain A" in text
    assert f"set sphere_scale, {scale}, resi 4 and chain A" in text
    # ...and the other residues span the full 0–1 range without them.
    assert "set sphere_scale, 1.0000, resi 2 and chain A" in text
    assert "set sphere_scale, 0.0000, resi 1 and chain A" in text

    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    network.visualize(str(tmp_path / "site.pml"), sinks=[3])
    for name in ("site_betweenness_st_residues.pml", "site_contact_degree_residues.pml"):
        spheres = (tmp_path / "visualization" / name).read_text()
        assert f"set sphere_scale, {scale}, resi 3 and chain A" in spheres


def test_edge_traffic_matches_node_scores_on_a_chain():
    graph = nx.path_graph(["a", "b", "c", "T"])
    engine = _Engine(graph, True)
    sinks = [engine.index["T"]]
    _, weights = engine.source_weights(sinks)
    traffic = {}
    scores = engine.betweenness(sinks, weights, edge_traffic=traffic)
    key = lambda left, right: frozenset((engine.index[left], engine.index[right]))
    # Every source enters T through c: the last edge carries all traffic.
    assert traffic[key("c", "T")] == pytest.approx(1.0)
    # An edge into a non-sink carries that node's score.
    assert traffic[key("a", "b")] == pytest.approx(scores[engine.index["b"]])


def _two_sink_graph():
    # A long arm a-b-c-d into T1, and a short spur e into T2 off d.
    graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "T1"), ("d", "e"), ("e", "T2")])
    graph.add_edge("T1", "x")
    return graph


def test_traffic_paths_cover_traffic_and_every_sink_reaches_all_sinks():
    graph = _two_sink_graph()
    one = traffic_paths(graph, ["T1", "T2"], top_n=1)
    assert len(one) == 1
    assert one[0][1][0] == "a"                      # the most distal source carries the most traffic
    assert "covers" in one[0][0]
    every = traffic_paths(graph, ["T1", "T2"], top_n=1, every_sink=True)
    assert {path[-1] for _, path in every} == {"T1", "T2"}
    coverage = [float(label.rsplit(" ", 1)[1].rstrip("%")) for label, _ in traffic_paths(graph, ["T1", "T2"], top_n=10)]
    assert coverage == sorted(coverage) and coverage[-1] == pytest.approx(100.0)


def test_communication_paths_modes(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    for mode in ("traffic", "every_sink", "distal"):
        paths = network.communication_paths([3], path_mode=mode)
        assert paths and all(path[-1] == "ALA-3-A" for path in paths)
    with pytest.raises(ValueError, match="path_mode"):
        network.communication_paths([3], path_mode="nearest")
    network.visualize(str(tmp_path / "distal.pml"), sinks=[3], path_mode="distal")
    text = (tmp_path / "visualization" / "distal_communication_interactions.pml").read_text()
    assert "source:" in text


def _square():
    # s-x-t has length 2.0; s-y-t has length 2.1 (5% longer).
    graph = nx.Graph()
    graph.add_edge("s", "x", length=1.0)
    graph.add_edge("x", "t", length=1.0)
    graph.add_edge("s", "y", length=1.0)
    graph.add_edge("y", "t", length=1.1)
    return graph


def test_pair_paths_shortest_first_and_margin():
    graph = _square()
    exact, _ = representative_pair_paths(graph, "s", "t", within=0.0)
    assert exact["path"].tolist() == [["s", "x", "t"]]
    assert exact["coverage"].iloc[-1] == pytest.approx(1.0)
    near, usage = representative_pair_paths(graph, "s", "t", within=0.06)
    assert near["path"].tolist() == [["s", "x", "t"], ["s", "y", "t"]]
    assert near["length_excess"].tolist() == pytest.approx([0.0, 0.05])
    assert near["coverage"].tolist() == pytest.approx([0.5, 1.0])
    assert usage[frozenset(("s", "y"))] == pytest.approx(0.5)
    unweighted, _ = representative_pair_paths(graph, "s", "t", within=0.0, weighted=False)
    assert len(unweighted) == 2                     # tied at two hops


def test_pair_paths_errors():
    graph = _square()
    graph.add_node("island")
    with pytest.raises(nx.NetworkXNoPath):
        representative_pair_paths(graph, "s", "island")
    with pytest.raises(ValueError, match="differ"):
        representative_pair_paths(graph, "s", "s")
    with pytest.raises(ValueError, match="within"):
        representative_pair_paths(graph, "s", "t", within=-0.1)


def test_get_shortest_paths_and_visualize_pairs(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3, occupancy=0.9)])
    paths = network.get_shortest_paths(1, 3, within=1.0)
    assert paths["path"].iloc[0] == ["ALA-1-A", "ALA-3-A"]
    assert ["ALA-1-A", "ALA-2-A", "ALA-3-A"] in paths["path"].tolist()
    with pytest.raises(ValueError, match="matches no residue"):
        network.get_shortest_paths(1, 99)

    written = network.visualize(str(tmp_path / "routes.pml"), pairs=[(1, 3)], within=1.0)
    assert [path.name for path in written] == ["routes_pairs_interactions.pml"]
    text = written[0].read_text()
    assert "group pair_01_path_1," in text
    assert "group pair_01_corridor," in text
    assert "group pair_01," not in text
    assert "group All_Pair_Paths, pair_01_path_1" in text
    assert not any(";" in line for line in text.splitlines() if line.startswith("#"))
    with pytest.raises(ValueError, match="pairs must be"):
        network.visualize(str(tmp_path / "bad.pml"), pairs=(1, 3))
    from itertools import combinations
    every = network.visualize(str(tmp_path / "all.pml"), pairs=combinations([1, 2, 3], 2))[0].read_text()
    assert "group pair_03_corridor," in every
    with pytest.raises(TypeError, match="sinks"):
        network.visualize(str(tmp_path / "bad.pml"), pairs=[(1, 3)], sinks=[3])
