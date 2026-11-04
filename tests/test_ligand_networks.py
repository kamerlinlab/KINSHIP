"""Ligand handling in contact analysis and the KIN, KIF, and WatCon networks.

Tests marked ``xfail(strict=True)`` record bugs that later phases of the
ligand work fix. Each one fails loudly once it passes, so its marker is
removed in the change that fixes it.
"""

import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kinship.contacts import ContactAnalyzer
from kinship.contacts.contact_result import ContactResult
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.core.interaction import Interaction

GTP_PDB = Path(__file__).resolve().parent / "1XTS_with_H.pdb"
# Protein residues whose backbone NH (and LYS19 NZ) hydrogen-bond GTP
# phosphates in 1XTS within 3.2 Å and at least 150 degrees.
GTP_HBOND_PARTNERS = {18, 19, 20, 21}


def _pdb_line(serial, name, resname, resid, xyz, element, record="ATOM", chain="A"):
    atom_name = f" {name:<3}" if len(name) < 4 else name
    x, y, z = xyz
    return (
        f"{record:<6}{serial:>5} {atom_name} {resname:>3} {chain}{resid:>4}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}\n"
    )


def _write_pdb(path, atoms):
    path.write_text(
        "".join(_pdb_line(index + 1, *atom) for index, atom in enumerate(atoms)) + "END\n"
    )
    return path


def _endpoints(result, name):
    return [
        endpoint
        for interaction in result.interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name == name
    ]


def _keys(result, name=None):
    return {
        interaction.key
        for interaction in result.interactions
        if name is None or name in (interaction.endpoint1.name, interaction.endpoint2.name)
    }


def _analyze_quietly(analyzer, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return analyzer.analyze(*args, verbose=False, **kwargs)


@pytest.fixture(scope="module")
def gtp_pdb(tmp_path_factory):
    target = tmp_path_factory.mktemp("gtp") / GTP_PDB.name
    shutil.copy(GTP_PDB, target)
    return target


@pytest.fixture(scope="module")
def gtp_results(gtp_pdb):
    """1XTS analyzed with and without the ligand named, and with and without waters."""
    analyzer = ContactAnalyzer()
    return {
        (ligands, waters): _analyze_quietly(
            analyzer,
            str(gtp_pdb),
            ligands=["GTP"] if ligands else None,
            include_waters=waters,
        )
        for ligands in (False, True)
        for waters in (False, True)
    }


@pytest.fixture(scope="module")
def renamed_ligand_pdb(tmp_path_factory):
    """1XTS with GTP renamed LIG and its C4' renamed C4Q.

    A drug-like ligand has no atom named CA, C4', or P, so it must not depend
    on those names to be found.
    """
    lines = []
    for line in GTP_PDB.read_text().splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")) and line[17:20] == "GTP":
            line = line[:17] + "LIG" + line[20:]
            if line[12:16] == " C4'":
                line = line[:12] + " C4Q" + line[16:]
        lines.append(line)
    target = tmp_path_factory.mktemp("lig") / "renamed.pdb"
    target.write_text("".join(lines))
    return target


# --- Phase 1: which molecules are analyzed -----------------------------------


def test_unnamed_ligand_is_left_out_with_a_warning(gtp_pdb):
    analyzer = ContactAnalyzer()
    for include_waters in (False, True):
        with pytest.warns(UserWarning, match="GTP-179-A") as caught:
            result = analyzer.analyze(
                str(gtp_pdb), include_waters=include_waters, verbose=False
            )
        assert not _endpoints(result, "GTP")
        assert result.metadata["ligands"] == []
        # The single-atom ion is left out without being listed.
        assert not any("MG-178" in str(item.message) for item in caught)


def test_named_ligand_contacts_do_not_depend_on_include_waters(gtp_results):
    without_waters = _keys(gtp_results[(True, False)], "GTP")
    with_waters = _keys(gtp_results[(True, True)], "GTP")
    assert len(without_waters) > 0
    assert without_waters == with_waters
    assert gtp_results[(True, False)].metadata["ligands"] == ["GTP-179-A"]


def test_include_waters_keeps_every_protein_contact(gtp_results):
    """The old water shell was a sphere around the protein center and dropped most residues."""
    assert _keys(gtp_results[(False, False)]) == _keys(gtp_results[(False, True)])
    protein_only = _keys(gtp_results[(False, False)])
    with_ligand = _keys(gtp_results[(True, False)])
    assert protein_only < with_ligand
    assert with_ligand - protein_only == _keys(gtp_results[(True, False)], "GTP")


def test_ligand_without_backbone_atom_names_is_detected(gtp_results, renamed_ligand_pdb):
    renamed = _analyze_quietly(ContactAnalyzer(), str(renamed_ligand_pdb), ligands=["LIG"])
    partners = {
        (endpoint.name, endpoint.number)
        for interaction in renamed.interactions
        if "LIG" in (interaction.endpoint1.name, interaction.endpoint2.name)
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name != "LIG"
    }
    expected = {
        (endpoint.name, endpoint.number)
        for interaction in gtp_results[(True, False)].interactions
        if "GTP" in (interaction.endpoint1.name, interaction.endpoint2.name)
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name != "GTP"
    }
    assert partners and partners == expected


def test_ca_only_was_removed(gtp_pdb):
    with pytest.raises(TypeError, match="ligands="):
        ContactAnalyzer().analyze(str(gtp_pdb), ca_only=True)


@pytest.mark.parametrize(
    "ligands, message",
    [
        ("GTP", "Pass residue names as a list"),
        (["ZZZ"], "matched no atoms"),
        (["GTP", "ALA"], "must not select protein"),
    ],
)
def test_ligands_argument_errors(gtp_pdb, ligands, message):
    with pytest.raises(ValueError, match=message):
        ContactAnalyzer().analyze(str(gtp_pdb), ligands=ligands, verbose=False)


def test_ligands_accepts_a_selection_and_a_label_map(gtp_pdb):
    analyzer = ContactAnalyzer()
    by_selection = _analyze_quietly(analyzer, str(gtp_pdb), ligands="resname GTP and resid 179")
    by_label = _analyze_quietly(analyzer, str(gtp_pdb), ligands={"GTP": "LIG"})
    assert by_selection.metadata["ligands"] == ["GTP-179-A"]
    assert by_label.metadata["ligand_labels"] == {"GTP": "LIG"}
    assert _keys(by_selection, "GTP") == _keys(by_label, "GTP")


@pytest.fixture
def shell_pdb(tmp_path):
    """Two residues 30 Å apart, a ligand, and four waters.

    Water 10 sits by ALA 1 and water 11 by ALA 2, both about 15 Å from the
    protein center. Water 12 is near only the ligand; water 13 is near nothing.
    """
    return _write_pdb(tmp_path / "shell.pdb", [
        ("CA", "ALA", 1, (0.0, 0.0, 0.0), "C"),
        ("O", "ALA", 1, (1.2, 1.2, 0.0), "O"),
        ("H", "ALA", 1, (-0.6, -0.8, 0.0), "H"),
        ("CA", "ALA", 2, (30.0, 0.0, 0.0), "C"),
        ("O", "ALA", 2, (31.2, 1.2, 0.0), "O"),
        ("N1", "LIG", 3, (-12.0, 0.0, 0.0), "N", "HETATM"),
        ("C1", "LIG", 3, (-13.4, 0.0, 0.0), "C", "HETATM"),
        ("O", "HOH", 10, (1.2, 4.0, 0.0), "O", "HETATM"),
        ("O", "HOH", 11, (31.2, 4.0, 0.0), "O", "HETATM"),
        ("O", "HOH", 12, (-12.0, 3.0, 0.0), "O", "HETATM"),
        ("O", "HOH", 13, (60.0, 30.0, 0.0), "O", "HETATM"),
    ])


def _water_numbers(result):
    return {endpoint.number for endpoint in _endpoints(result, "HOH")}


def test_water_shell_surrounds_every_macromolecule_and_named_ligand_atom(shell_pdb):
    analyzer = ContactAnalyzer()
    options = dict(include_waters=True, water_contacts_only=True)
    protein_only = _analyze_quietly(analyzer, str(shell_pdb), **options)
    with_ligand = _analyze_quietly(analyzer, str(shell_pdb), ligands=["LIG"], **options)
    assert _water_numbers(protein_only) == {10, 11}
    assert _water_numbers(with_ligand) == {10, 11, 12}


def test_watcon_static_structure_uses_the_water_shell(shell_pdb):
    from kinship.watcon.watcon_network import WatConNetwork

    network = WatConNetwork()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        network.add_structure("s", topology=str(shell_pdb), ligands=["LIG"])
    assert _water_numbers(network.results["s"]) == {10, 11, 12}
    assert len(network.water_coordinates["s"]) == 3


def test_ligand_with_nucleic_acid_warns_that_stacking_is_not_detected(tmp_path):
    pdb = _write_pdb(tmp_path / "dna_ligand.pdb", [
        ("P", "DA", 1, (0.0, 0.0, 0.0), "P"),
        ("C4'", "DA", 1, (1.5, 0.0, 0.0), "C"),
        ("N1", "DA", 1, (3.0, 0.0, 0.0), "N"),
        ("C1", "LIG", 5, (3.0, 3.4, 0.0), "C", "HETATM"),
        ("C2", "LIG", 5, (4.4, 3.4, 0.0), "C", "HETATM"),
        ("H1", "LIG", 5, (2.5, 4.3, 0.0), "H", "HETATM"),
    ])
    with pytest.warns(UserWarning, match="nucleobase stacking is not detected"):
        ContactAnalyzer().analyze(str(pdb), ligands=["LIG"], verbose=False)


def _fast_universe(tmp_path, ligand_resid=99, n_frames=2):
    """Two alanines and a ligand numbered after them, on an on-disk DCD with charges."""
    from MDAnalysis import Universe, Writer

    pdb = _write_pdb(tmp_path / "fast_ligand.pdb", [
        ("N", "ALA", 1, (0.0, 0.0, 0.0), "N"),
        ("CA", "ALA", 1, (1.5, 0.0, 0.0), "C"),
        ("C", "ALA", 1, (2.0, 1.4, 0.0), "C"),
        ("O", "ALA", 1, (1.5, 2.4, 0.0), "O"),
        ("CB", "ALA", 1, (2.0, -0.8, 1.2), "C"),
        ("H", "ALA", 1, (-0.6, -0.8, 0.0), "H"),
        ("N", "ALA", 5, (8.0, 0.0, 0.0), "N"),
        ("CA", "ALA", 5, (9.5, 0.0, 0.0), "C"),
        ("C", "ALA", 5, (10.0, 1.4, 0.0), "C"),
        ("O", "ALA", 5, (9.5, 2.4, 0.0), "O"),
        ("CB", "ALA", 5, (10.0, -0.8, 1.2), "C"),
        ("C1", "LIG", ligand_resid, (2.0, -0.8, 4.7), "C", "HETATM"),
        ("N1", "LIG", ligand_resid, (2.0, -0.8, 6.1), "N", "HETATM"),
        ("H1", "LIG", ligand_resid, (2.0, -0.8, 7.1), "H", "HETATM"),
    ])
    dcd = tmp_path / "fast_ligand.dcd"
    universe = Universe(str(pdb))
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for frame in range(n_frames):
            universe.atoms.positions = universe.atoms.positions + 0.02 * frame
            writer.write(universe.atoms)
    loaded = Universe(str(pdb), str(dcd))
    loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
    return loaded, pdb, dcd


def test_fast_trajectory_includes_a_named_ligand_numbered_after_the_protein(tmp_path):
    analyzer = ContactAnalyzer()
    universe, pdb, dcd = _fast_universe(tmp_path)
    named = analyzer._analyze_universe(
        universe, str(pdb), trajectory=str(dcd), ligands=["LIG"], verbose=False
    )
    assert named.metadata["method"] == "fast"
    assert {endpoint.number for endpoint in _endpoints(named, "LIG")} == {99}

    universe, pdb, dcd = _fast_universe(tmp_path)
    with pytest.warns(UserWarning, match="LIG-99-A"):
        unnamed = analyzer._analyze_universe(
            universe, str(pdb), trajectory=str(dcd), verbose=False
        )
    assert not _endpoints(unnamed, "LIG")


def test_fast_trajectory_rejects_a_ligand_sharing_a_protein_number(tmp_path):
    universe, pdb, dcd = _fast_universe(tmp_path, ligand_resid=5)
    with pytest.raises(ValueError, match="share a number"):
        ContactAnalyzer()._analyze_universe(
            universe, str(pdb), trajectory=str(dcd), ligands=["LIG"], verbose=False
        )


def test_networks_pass_ligands_through(gtp_pdb):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kin.add_structure("named", topology=str(gtp_pdb), ligands=["GTP"])
        kin.add_structure("unnamed", topology=str(gtp_pdb))
    assert _endpoints(kin.results["named"], "GTP")
    assert not _endpoints(kin.results["unnamed"], "GTP")


# --- Later phases: recorded bugs ---------------------------------------------


@pytest.mark.xfail(strict=True, reason="Phase 2: named ligands get kind LIGAND and part 'whole'")
def test_named_ligand_endpoints_are_ligands_with_part_whole(gtp_results):
    endpoints = _endpoints(gtp_results[(True, False)], "GTP")
    assert endpoints
    assert {endpoint.kind for endpoint in endpoints} == {MoleculeKind.LIGAND}
    assert {endpoint.part for endpoint in endpoints} == {"whole"}


@pytest.mark.xfail(strict=True, reason="Phase 4: ligand donors/acceptors are not read from protein atom names")
def test_gtp_p_loop_hydrogen_bonds_are_detected(gtp_results):
    partners = {
        endpoint.number
        for interaction in gtp_results[(True, False)].interactions
        if interaction.interaction_type == InteractionType.HBOND
        and "GTP" in (interaction.endpoint1.name, interaction.endpoint2.name)
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if endpoint.name != "GTP"
    }
    assert GTP_HBOND_PARTNERS <= partners


def _sapt_result(ligand_atom, protein_atom="NZ", residue_id="LYS-16-A", frames=None):
    from kinship.ligand.ligand_analyzer import LigandInteractionResult, ResidueInteraction

    result = LigandInteractionResult(
        ligand_name="GTP",
        protein_name="protein",
        residue_interactions=[ResidueInteraction(
            residue_id=residue_id,
            interaction_type=InteractionType.HBOND,
            total_energy=-3.0, elst=-3.0, exch=0.0, ind=0.0, disp=0.0,
            n_atom_pairs=3, distance=2.9,
            ligand_atom=ligand_atom, protein_atom=protein_atom,
        )],
        total_elst=-3.0, total_exch=0.0, total_ind=0.0, total_disp=0.0,
        metadata={"ligand_residue_ids": ["GTP-179-A"], "ligand_resname": "GTP"},
    )
    if frames is not None:
        result.frame_energies = pd.DataFrame({
            "frame": list(range(frames)),
            "residue": [residue_id] * frames,
            "total": [-3.0] * frames,
        })
    return result


@pytest.mark.xfail(strict=True, reason="Phase 5: contact atoms are part of the AP-Net contact identity")
def test_apnet_contacts_through_different_atoms_are_one_contact():
    first = _sapt_result("O1G").to_contact_result()
    second = _sapt_result("O2G").to_contact_result()
    assert first.interactions[0].key == second.interactions[0].key


@pytest.mark.xfail(strict=True, reason="Phase 5: AP-Net contacts use ligand number 9999, chain L")
def test_apnet_contacts_use_the_real_ligand_residue():
    ligand = _sapt_result("O1G").to_contact_result().interactions[0].endpoint1
    assert (ligand.name, ligand.number, ligand.chain) == ("GTP", 179, "A")


@pytest.mark.xfail(strict=True, reason="Phase 5: merge leaves the ligand as two graph nodes")
def test_merge_puts_geometric_and_apnet_contacts_on_one_ligand_node():
    site = ContactResult(interactions=[Interaction(
        Endpoint.from_residue("GTP", 179, chain="A"),
        Endpoint(MoleculeKind.WATER_SITE, "WCL", 1001, coordinate=(0.0, 0.0, 0.0),
                 attributes={"site_id": 1001}),
        InteractionType.VDW,
    )])
    merged = site.merge(_sapt_result("O1G").to_contact_result())
    assert {endpoint.node_id() for endpoint in _endpoints(merged, "GTP")} == {"GTP-179-A"}


def _merged_trajectory():
    protein = ContactResult(
        interactions=[Interaction(
            Endpoint.from_residue("ALA", 1, chain="A"),
            Endpoint.from_residue("GLY", 5, chain="A"),
            InteractionType.VDW,
        )],
        scores=pd.DataFrame({"ALA1 GLY5 vdw sc-sc": [1.0, 1.0, 0.0]}),
        scoring_type="sigmoid",
    )
    return protein.merge(_sapt_result("O1G", frames=3).to_contact_result())


@pytest.mark.xfail(strict=True, reason="Phase 7: score columns are named three different ways")
def test_filter_by_occupancy_on_a_merged_result():
    filtered = _merged_trajectory().filter_by_occupancy(0.5)
    assert filtered.n_interactions == 2


@pytest.mark.xfail(strict=True, reason="Phase 7: score columns are named three different ways")
def test_filter_by_type_on_a_merged_result():
    filtered = _merged_trajectory().filter_by_type([InteractionType.HBOND])
    assert filtered.n_interactions == 1


@pytest.mark.xfail(strict=True, reason="Phase 7: residue importance parses token feature names")
def test_kif_residue_importance_is_not_empty():
    rng = np.random.default_rng(0)
    target = rng.normal(size=40)
    result = ContactResult(
        interactions=[
            Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                        Endpoint.from_residue("GLY", 5, chain="A"), InteractionType.VDW),
            Interaction(Endpoint.from_residue("GTP", 179, chain="A"),
                        Endpoint.from_residue("LYS", 16, chain="A"), InteractionType.HBOND),
        ],
        scores=pd.DataFrame({"a": rng.random(40), "b": (target > 0).astype(float)}),
        scoring_type="sigmoid",
    )
    kif = result.to_kif_network(target)
    kif.calculate_importance_scores()
    assert kif.calculate_residue_importance()


def _ligand_endpoint(name, number):
    return Endpoint.from_residue(name, number, chain="A", part="whole", kind=MoleculeKind.LIGAND)


def _aligned_kin(contacts):
    from kinship.alignment.msa import MultipleSequenceAlignment
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork("aligned")
    for name, interactions in contacts.items():
        kin.add_structure(name, interactions)
    return kin.align(
        msa=MultipleSequenceAlignment(sequences={name: "AKGS" for name in contacts}),
        residue_maps={},
    )


@pytest.mark.xfail(strict=True, reason="Phase 6: ligand numbers are mapped onto protein MSA columns")
def test_aligned_kin_does_not_match_a_ligand_to_a_protein_residue():
    lysine = Endpoint.from_residue("LYS", 2, chain="A")
    kin = _aligned_kin({
        "with_ligand": [Interaction(_ligand_endpoint("LIG", 1), lysine, InteractionType.HBOND)],
        "protein": [Interaction(Endpoint.from_residue("ALA", 1, chain="A"), lysine, InteractionType.HBOND)],
    })
    assert kin.find_conserved_interactions(min_conservation=1.0) == []


@pytest.mark.xfail(strict=True, reason="Phase 6: aligned KIN drops ligand contacts")
def test_aligned_kin_conserves_a_ligand_contact_across_numbering():
    kin = _aligned_kin({
        "first": [Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 2, chain="A"),
                              InteractionType.HBOND)],
        "second": [Interaction(_ligand_endpoint("ATP", 301), Endpoint.from_residue("LYS", 2, chain="A"),
                               InteractionType.HBOND)],
    })
    assert len(kin.find_conserved_interactions(min_conservation=1.0)) == 1


@pytest.mark.xfail(strict=True, reason="Phase 6: ligand–water edges count as water-macromolecule")
def test_watcon_classifies_water_ligand_edges():
    from kinship.watcon.analysis import classify_edge

    edge = Interaction(
        _ligand_endpoint("ATP", 300),
        Endpoint.from_residue("HOH", 10, chain="W"),
        InteractionType.HBOND,
    )
    assert classify_edge(edge) == "water-ligand"


@pytest.mark.xfail(strict=True, reason="Phase 6: no way to drop ligand contacts from a result")
def test_without_ligands_keeps_scores_aligned():
    protein = Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                          Endpoint.from_residue("GLY", 5, chain="A"), InteractionType.VDW)
    ligand = Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 2, chain="A"),
                         InteractionType.HBOND)
    result = ContactResult(
        interactions=[protein, ligand],
        scores=pd.DataFrame({"p": [1.0, 0.0], "l": [1.0, 1.0]}),
    )
    trimmed = result.without_ligands()
    assert trimmed.interactions == [protein]
    assert trimmed.scores.iloc[:, 0].tolist() == [1.0, 0.0]
