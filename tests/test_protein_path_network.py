"""Tests for ProteinPathNetwork (contacts + covalent neighbors)."""

import pandas as pd
import pytest

from kinship.core.contact_result import ContactResult
from kinship.core.interaction import Interaction
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint
from kinship.protein_path import (
    ProteinPathNetwork,
    seed_pair_geodesics,
    select_paths_for_pymol,
    shortest_path_via_node,
)
from kinship.core.interaction_network import InteractionNetwork
from kinship.kin.kin_network import KINNetwork

# Residues 1-2-3 are peptide-bonded; residue 10 is on the same chain but
# spatially far so the 3–10 C–N distance is a chain break.
CHAIN_BREAK_PDB = """\
ATOM      1  N   ALA A   1      0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1      1.450   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1      2.000   1.200   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1      1.600   2.300   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1      1.950  -0.800   1.200  1.00  0.00           C
ATOM      6  N   ALA A   2      3.200   1.200   0.000  1.00  0.00           N
ATOM      7  CA  ALA A   2      4.650   1.200   0.000  1.00  0.00           C
ATOM      8  C   ALA A   2      5.200   2.400   0.000  1.00  0.00           C
ATOM      9  O   ALA A   2      4.800   3.500   0.000  1.00  0.00           O
ATOM     10  CB  ALA A   2      5.150   0.400   1.200  1.00  0.00           C
ATOM     11  N   ALA A   3      6.400   2.400   0.000  1.00  0.00           N
ATOM     12  CA  ALA A   3      7.850   2.400   0.000  1.00  0.00           C
ATOM     13  C   ALA A   3      8.400   3.600   0.000  1.00  0.00           C
ATOM     14  O   ALA A   3      8.000   4.700   0.000  1.00  0.00           O
ATOM     15  CB  ALA A   3      8.350   1.600   1.200  1.00  0.00           C
ATOM     16  N   ALA A  10     40.000   0.000   0.000  1.00  0.00           N
ATOM     17  CA  ALA A  10     41.450   0.000   0.000  1.00  0.00           C
ATOM     18  C   ALA A  10     42.000   1.200   0.000  1.00  0.00           C
ATOM     19  O   ALA A  10     41.600   2.300   0.000  1.00  0.00           O
ATOM     20  CB  ALA A  10     41.950  -0.800   1.200  1.00  0.00           C
HETATM   21  O   HOH A  99      4.000   8.000   0.000  1.00  0.00           O
END
"""


def _pdb(tmp_path):
    path = tmp_path / "path_chain.pdb"
    path.write_text(CHAIN_BREAK_PDB)
    return path


def _contact(num_a, num_b, occupancy=1.0, itype=InteractionType.HYDROPHOBIC):
    return Interaction(
        Endpoint.from_residue("ALA", num_a, chain="A", part="sc"),
        Endpoint.from_residue("ALA", num_b, chain="A", part="sc"),
        itype,
        occupancy=occupancy,
    )


def test_graph_includes_all_protein_residues_and_skips_chain_break(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])

    graph = network.to_networkx()
    assert set(graph.nodes) == {"ALA-1-A", "ALA-2-A", "ALA-3-A", "ALA-10-A"}
    assert not any(node.startswith("HOH") for node in graph.nodes)

    assert graph.has_edge("ALA-1-A", "ALA-2-A")
    assert graph.has_edge("ALA-2-A", "ALA-3-A")
    assert not graph.has_edge("ALA-3-A", "ALA-10-A")
    assert "covalent" in graph["ALA-1-A"]["ALA-2-A"]["edge_kind"]
    assert "contact" in graph["ALA-1-A"]["ALA-3-A"]["edge_kind"]


def test_from_structure_can_exclude_vdw(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(
        topology,
        [_contact(1, 3, itype=InteractionType.VDW), _contact(1, 10)],
        exclude_types=("vdw",),
    )
    graph = network.to_networkx()
    assert not graph.has_edge("ALA-1-A", "ALA-3-A")
    assert "contact" in graph["ALA-1-A"]["ALA-10-A"]["edge_kind"]


def test_path_walks_covalent_neighbors_without_direct_contact(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, interactions=[])

    assert network.get_shortest_path("ALA-1-A", "ALA-3-A") == [
        "ALA-1-A",
        "ALA-2-A",
        "ALA-3-A",
    ]


def test_occupancy_threshold_drops_weak_contacts(tmp_path):
    topology = _pdb(tmp_path)
    contacts = [_contact(1, 3, occupancy=0.9), _contact(1, 10, occupancy=0.2)]
    network = ProteinPathNetwork.from_structure(topology, contacts, min_occupancy=0.5)
    graph = network.to_networkx()

    assert graph.has_edge("ALA-1-A", "ALA-3-A")
    assert "contact" in graph["ALA-1-A"]["ALA-3-A"]["edge_kind"]
    assert not graph.has_edge("ALA-1-A", "ALA-10-A")


def test_contact_result_occupancy_channel(tmp_path):
    topology = _pdb(tmp_path)
    strong = _contact(1, 3)
    weak = _contact(1, 10)
    result = ContactResult(
        interactions=[strong, weak],
        source_file=str(topology),
        scores=pd.DataFrame([[1.0, 0.0], [1.0, 0.0]], columns=[0, 1]),
        scoring_type="binary",
    )
    network = ProteinPathNetwork.from_structure(topology, result, min_occupancy=0.5)
    graph = network.to_networkx()
    assert graph.has_edge("ALA-1-A", "ALA-3-A")
    assert not graph.has_edge("ALA-1-A", "ALA-10-A")


def test_classify_and_rank_nodes(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])
    classes = network.classify_nodes()

    assert classes["ALA-1-A"] == "both"
    assert classes["ALA-3-A"] == "both"
    assert classes["ALA-2-A"] == "covalent_only"
    assert classes["ALA-10-A"] == "isolated"

    ranked = network.rank_nodes()
    assert list(ranked.columns)[:4] == ["node_id", "class", "degree", "betweenness"]
    assert ranked.loc[ranked["node_id"] == "ALA-2-A", "degree"].iloc[0] == 2
    assert ranked.loc[ranked["node_id"] == "ALA-10-A", "betweenness"].iloc[0] == pytest.approx(0.0)
    assert ranked["betweenness_rank"].min() == 1


def test_cpl_uses_covalent_edges(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, interactions=[])
    assert network.get_CPL(exclude_single_points=True) == pytest.approx(4 / 3)


def test_from_kin_uses_conservation_threshold(tmp_path):
    topology = _pdb(tmp_path)
    kin = KINNetwork("family")
    kin.add_structure("s1", [_contact(1, 3), _contact(1, 10)])
    kin.add_structure("s2", [_contact(1, 3)])

    network = ProteinPathNetwork.from_kin(kin, topology, min_conservation=1.0)
    graph = network.to_networkx()
    assert "contact" in graph["ALA-1-A"]["ALA-3-A"]["edge_kind"]
    assert not graph.has_edge("ALA-1-A", "ALA-10-A")


def test_from_kin_aligned_uses_the_topology_numbering(tmp_path):
    from kinship.alignment.msa import MultipleSequenceAlignment

    topology = _pdb(tmp_path)
    kin = KINNetwork("family")
    # s2 is numbered from 11 and added first, so its numbering is the default.
    kin.add_structure("s2", [_contact(11, 13)])
    kin.add_structure("s1", [_contact(1, 3), _contact(1, 10)], topology=str(topology))
    kin.align(
        msa=MultipleSequenceAlignment(sequences={"s1": "AAAA", "s2": "AAAA"}),
        residue_maps={
            "s1": {1: ("ALA", 1), 2: ("ALA", 2), 3: ("ALA", 3), 4: ("ALA", 10)},
            "s2": {1: ("ALA", 11), 2: ("ALA", 12), 3: ("ALA", 13), 4: ("ALA", 20)},
        },
    )

    graph = ProteinPathNetwork.from_kin(kin, topology, min_conservation=1.0).to_networkx()
    assert "contact" in graph["ALA-1-A"]["ALA-3-A"]["edge_kind"]
    assert not graph.has_edge("ALA-1-A", "ALA-10-A")

    with pytest.raises(ValueError, match="Unknown structure"):
        ProteinPathNetwork.from_kin(kin, tmp_path / "missing.pdb")


def test_from_network_rejects_unknown_score(tmp_path):
    topology = _pdb(tmp_path)
    kin = KINNetwork("family")
    kin.add_structure("s1", [_contact(1, 3)])
    with pytest.raises(ValueError, match="score must be"):
        ProteinPathNetwork.from_network(kin, topology, score="mutual_info")


def test_from_network_conservation_requires_kin(tmp_path):
    with pytest.raises(TypeError, match="KINNetwork"):
        ProteinPathNetwork.from_network(
            InteractionNetwork("plain"), _pdb(tmp_path), score="conservation"
        )


def test_from_network_conservation_defaults_to_kin_threshold(tmp_path):
    kin = KINNetwork("family")
    kin.conserved_threshold = 1.0
    kin.add_structure("s1", [_contact(1, 3), _contact(1, 10)])
    kin.add_structure("s2", [_contact(1, 3)])

    network = ProteinPathNetwork.from_network(kin, _pdb(tmp_path), score="conservation")
    assert not network.to_networkx().has_edge("ALA-1-A", "ALA-10-A")
    assert network.metadata["min_score"] == 1.0


def test_blank_chain_monomer_assigns_a_not_system(tmp_path):
    """No PDB chainID: assign_chain_ids labels unique residues A (segid SYSTEM is ignored)."""
    topology = tmp_path / "no_chain.pdb"
    topology.write_text(CHAIN_BREAK_PDB.replace("ALA A", "ALA  "))
    contact = Interaction(
        Endpoint.from_residue("ALA", 1, chain="SYSTEM", part="sc"),
        Endpoint.from_residue("ALA", 3, chain="", part="sc"),
        InteractionType.HYDROPHOBIC,
    )
    network = ProteinPathNetwork.from_structure(topology, [contact])
    graph = network.to_networkx()
    assert set(graph.nodes) == {"ALA-1-A", "ALA-2-A", "ALA-3-A", "ALA-10-A"}
    assert all(data["chain"] == "A" for _, data in graph.nodes(data=True))
    assert "contact" in graph["ALA-1-A"]["ALA-3-A"]["edge_kind"]


def _dimer_no_chain_pdb() -> str:
    """Two ALA 1–2 copies with blank chain columns, spatially separated."""
    atom_offsets = (
        ("N", 0.000, 0.000, 0.000, "N"),
        ("CA", 1.450, 0.000, 0.000, "C"),
        ("C", 2.000, 1.200, 0.000, "C"),
        ("O", 1.600, 2.300, 0.000, "O"),
        ("CB", 1.950, -0.800, 1.200, "C"),
    )
    lines = []
    serial = 1
    for copy_y in (0.0, 40.0):
        for resid, origin_x, origin_y in ((1, 0.0, 0.0), (2, 3.2, 1.2)):
            for name, dx, dy, dz, element in atom_offsets:
                lines.append(
                    f"ATOM  {serial:5d} {name:^4s} ALA  {resid:4d}    "
                    f"{origin_x + dx:8.3f}{copy_y + origin_y + dy:8.3f}{dz:8.3f}"
                    f"  1.00  0.00          {element:>2s}"
                )
                serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_unchained_dimer_assigns_a_and_b(tmp_path):
    topology = tmp_path / "dimer.pdb"
    topology.write_text(_dimer_no_chain_pdb())
    contact = Interaction(
        Endpoint.from_residue("ALA", 1, chain="A", part="sc"),
        Endpoint.from_residue("ALA", 1, chain="B", part="sc"),
        InteractionType.HYDROPHOBIC,
    )
    network = ProteinPathNetwork.from_structure(topology, [contact])
    graph = network.to_networkx()
    assert {"ALA-1-A", "ALA-2-A", "ALA-1-B", "ALA-2-B"} == set(graph.nodes)
    assert not any("SYSTEM" in node for node in graph.nodes)
    assert graph.has_edge("ALA-1-A", "ALA-2-A")
    assert graph.has_edge("ALA-1-B", "ALA-2-B")
    assert "contact" in graph["ALA-1-A"]["ALA-1-B"]["edge_kind"]


def test_residue_focus_uses_shortest_paths_not_components(tmp_path):
    topology = _pdb(tmp_path)
    with_contact = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])
    # require=all: only geodesics that contain both 1 and 3 (the 1–3 contact)
    shortcut = with_contact.to_networkx(residues=[1, 3], require="all")
    assert set(shortcut.nodes) == {"ALA-1-A", "ALA-3-A"}
    assert shortcut.has_edge("ALA-1-A", "ALA-3-A")
    assert "ALA-2-A" not in shortcut

    # require=any: every geodesic that touches 1 or 3, including 1–2 and 2–3
    any_touch = with_contact.to_networkx(residues=[1, 3], require="any")
    assert "ALA-2-A" in any_touch

    backbone = ProteinPathNetwork.from_structure(topology, interactions=[])
    via_chain = backbone.to_networkx(residues=[1, 3], require="all")
    assert set(via_chain.nodes) == {"ALA-1-A", "ALA-2-A", "ALA-3-A"}
    assert via_chain.has_edge("ALA-1-A", "ALA-2-A")

    disconnected = backbone.to_networkx(residues=[1, 10], require="all")
    assert set(disconnected.nodes) == set()

    any_partial = backbone.to_networkx(residues=[1, 10], require="any")
    assert "ALA-1-A" in any_partial
    assert "ALA-2-A" in any_partial
    assert "ALA-3-A" in any_partial
    assert "ALA-10-A" in any_partial

    ranked = with_contact.rank_nodes(residues=[1, 3], require="all")
    assert set(ranked["node_id"]) == {"ALA-1-A", "ALA-3-A"}


def test_visualize_focused_shortest_path_contacts(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])
    output = tmp_path / "focus.pml"
    network.visualize(
        str(output),
        residues=[1, 3],
        require="all",
    )
    viz = tmp_path / "visualization"
    text = (viz / "focus_paths_interactions.pml").read_text()
    betweenness = (viz / "focus_betweenness_residues.pml").read_text()
    degree = (viz / "focus_degree_residues.pml").read_text()
    assert not (viz / "focus_residues.pml").exists()
    assert text.startswith("# Score: Protein-path dashes.")
    assert betweenness.startswith("# Score: Protein-path betweenness")
    assert degree.startswith("# Score: Protein-path degree")
    assert "sphere_scale" in betweenness
    assert "sphere_scale" in degree
    assert "# score:" in betweenness
    assert betweenness != degree
    assert "path_0001" in text
    assert "resi 1" in text
    assert "resi 3" in text
    assert "dash_color, red" in text
    assert "resi 10" not in text

    backbone = ProteinPathNetwork.from_structure(topology, interactions=[])
    peptide = tmp_path / "peptide.pml"
    backbone.visualize(str(peptide), residues=[1, 3], require="all", disable_paths=False)
    peptide_text = (tmp_path / "visualization" / "peptide_paths_interactions.pml").read_text()
    assert "dash_color, black" in peptide_text
    assert "group path_0001" in peptide_text
    assert "All_Seed_Paths" in peptide_text
    assert "Seed_Path_Covalent" not in peptide_text
    assert "resi 2" in peptide_text
    assert "_covalent" in peptide_text
    group_line = next(line for line in peptide_text.splitlines() if line.startswith("group path_0001,"))
    assert "_covalent" in group_line


def test_shortest_path_via_node_uses_hub_even_with_contact_shortcut(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])
    path = shortest_path_via_node(
        network.to_networkx(), "ALA-2-A", ["ALA-1-A", "ALA-3-A"]
    )
    assert path == ["ALA-1-A", "ALA-2-A", "ALA-3-A"]


def test_seed_pair_geodesics_uses_every_listed_residue(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, interactions=[])
    graph = network.to_networkx()
    paths = seed_pair_geodesics(graph, [1, 3])
    assert paths == [["ALA-1-A", "ALA-2-A", "ALA-3-A"]]
    assert seed_pair_geodesics(graph, [1, 10]) == []

    with_contact = ProteinPathNetwork.from_structure(topology, [_contact(1, 3)])
    contact_paths = seed_pair_geodesics(with_contact.to_networkx(), [1, 3])
    assert contact_paths == [["ALA-1-A", "ALA-3-A"]]


def test_select_paths_for_pymol_shortest_n():
    paths = [
        ["ALA-1-A", "ALA-2-A"],
        ["ALA-1-A", "ALA-2-A", "ALA-3-A"],
        ["ALA-1-A", "ALA-2-A", "ALA-3-A", "ALA-10-A"],
        ["ALA-3-A", "ALA-10-A"],
    ]
    seeds = {"ALA-1-A", "ALA-3-A"}
    shortest = select_paths_for_pymol(paths, n_paths=2, min_hops=2, seed_ids=seeds)
    assert shortest == [
        ["ALA-1-A", "ALA-2-A", "ALA-3-A"],
        ["ALA-1-A", "ALA-2-A", "ALA-3-A", "ALA-10-A"],
    ]
    seed_to_seed = select_paths_for_pymol(
        paths, n_paths=10, min_hops=2, seed_ids=seeds, endpoints="seeds"
    )
    assert seed_to_seed == [["ALA-1-A", "ALA-2-A", "ALA-3-A"]]


def test_visualize_caps_n_paths(tmp_path):
    topology = _pdb(tmp_path)
    network = ProteinPathNetwork.from_structure(topology, interactions=[])
    output = tmp_path / "capped.pml"
    network.visualize(
        str(output), residues=[1], require="any", n_paths=1, min_hops=2, endpoints="any"
    )
    text = (tmp_path / "visualization" / "capped_paths_interactions.pml").read_text()
    assert "path_0001" in text
    assert "path_0002" not in text

@pytest.mark.parametrize(
    "options, message",
    [
        ({"sinks": [3], "residues": [1]}, "residues"),
        ({"sinks": [3], "require": "all"}, "require"),
        ({"residues": [1, 3], "n_paths": 2}, "n_paths"),
        ({"residues": [1, 3], "endpoints": "seeds", "top_n": 2}, "top_n"),
        ({"require": "all"}, "require"),
    ],
)
def test_visualize_rejects_options_the_mode_does_not_use(tmp_path, options, message):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    with pytest.raises(TypeError, match=message):
        network.visualize(str(tmp_path / "bad.pml"), **options)
    assert not (tmp_path / "visualization").exists()


def test_visualize_rejects_null_options_with_profile(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    profile = network.communication_profile([3], n_null=0)
    with pytest.raises(TypeError, match="n_null"):
        network.visualize(str(tmp_path / "bad.pml"), sinks=[3], profile=profile, n_null=10)


def test_from_structure_rejects_analyze_options_with_contacts(tmp_path):
    with pytest.raises(TypeError, match="stride"):
        ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)], stride=10)


def test_empty_focused_graph_warns(tmp_path):
    network = ProteinPathNetwork.from_structure(_pdb(tmp_path), [_contact(1, 3)])
    with pytest.warns(UserWarning, match="no single shortest path"):
        assert network.to_networkx(residues=[1, 10], require="all").number_of_nodes() == 0
    with pytest.warns(UserWarning, match=r"\[99\]"):
        assert network.rank_nodes(residues=[1, 99], require="all").empty
