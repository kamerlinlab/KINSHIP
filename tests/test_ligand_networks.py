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
from kinship.kif import KIFNetwork
from kinship.core.contact_result import ContactResult
from kinship.core.interaction_types import InteractionType
from kinship.core.endpoints import Endpoint, MoleculeKind
from kinship.core.interaction import Interaction

GTP_PDB = Path(__file__).resolve().parent / "1XTS_with_H.pdb"
# Protein residues whose backbone NH (and LYS19 NZ) hydrogen-bond GTP
# phosphates in 1XTS within 3.2 Å and at least 150 degrees.
GTP_HBOND_PARTNERS = {18, 19, 20, 21}


def _pdb_line(serial, name, resname, resid, xyz, element, record="ATOM", chain="A"):
    atom_name = f" {name:<3}" if len(name) < 4 else name
    # Columns 18-21 hold the residue name, so a 4-letter name (TIP4) fills the gap.
    residue = f"{resname:>3} " if len(resname) < 4 else resname
    x, y, z = xyz
    return (
        f"{record:<6}{serial:>5} {atom_name} {residue}{chain}{resid:>4}    "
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
        return analyzer.analyze(*args, **kwargs)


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
                str(gtp_pdb), include_waters=include_waters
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
        ContactAnalyzer().analyze(str(gtp_pdb), ligands=ligands)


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


def _ligand_over_base(ligand):
    """The adenosine of ``_protein_dna_complex`` (without its partners) and ``ligand`` atoms."""
    base = [atom for atom in _expand(_protein_dna_complex()) if atom[1] == "DA"]
    return base + [(name, "LIG", 50, xyz, element, "HETATM") for name, xyz, element in ligand]


def _ligand_base_contacts(tmp_path, ligand):
    pdb = _write_pdb(tmp_path / "dna_ligand.pdb", _ligand_over_base(ligand))
    result = _analyze_quietly(ContactAnalyzer(), str(pdb), ligands=["LIG"])
    return {
        interaction.interaction_type: interaction
        for interaction in result.interactions
        if {interaction.endpoint1.name, interaction.endpoint2.name} == {"DA", "LIG"}
    }


def test_ligand_stacks_on_a_nucleobase(tmp_path):
    # A benzene 3.5 Å above the adenine six-membered ring, as an intercalator stacks.
    benzene = [(f"C{k + 1}", _polar(1.39, 60 * k, 3.5), "C") for k in range(6)]
    benzene += [(f"H{k + 1}", _polar(2.47, 60 * k, 3.5), "H") for k in range(6)]
    found = _ligand_base_contacts(tmp_path, benzene)
    assert InteractionType.PI_PI in found
    parts = {end.name: end.part for end in (found[InteractionType.PI_PI].endpoint1, found[InteractionType.PI_PI].endpoint2)}
    assert parts == {"DA": "bs", "LIG": "whole"}


def test_ligand_cation_over_a_nucleobase_is_cation_pi(tmp_path):
    # An ammonium nitrogen 3.6 Å above the adenine ring.
    nitrogen = (0.0, 0.0, 3.6)
    tetrahedron = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    ammonium = [("N1", nitrogen, "N")] + [
        (f"H{k + 1}", tuple(np.asarray(nitrogen) + 1.03 * np.asarray(v) / np.sqrt(3)), "H")
        for k, v in enumerate(tetrahedron)
    ]
    found = _ligand_base_contacts(tmp_path, ammonium)
    assert InteractionType.CATION_PI in found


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
        universe, str(pdb), trajectory=str(dcd), ligands=["LIG"]
    )
    assert named.metadata["method"] == "fast"
    assert {endpoint.number for endpoint in _endpoints(named, "LIG")} == {99}

    universe, pdb, dcd = _fast_universe(tmp_path)
    with pytest.warns(UserWarning, match="LIG-99-A"):
        unnamed = analyzer._analyze_universe(
            universe, str(pdb), trajectory=str(dcd)
        )
    assert not _endpoints(unnamed, "LIG")


def test_fast_trajectory_rejects_a_ligand_sharing_a_protein_number(tmp_path):
    universe, pdb, dcd = _fast_universe(tmp_path, ligand_resid=5)
    with pytest.raises(ValueError, match="share a number"):
        ContactAnalyzer()._analyze_universe(
            universe, str(pdb), trajectory=str(dcd), ligands=["LIG"]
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


def test_named_ligand_endpoints_are_ligands_with_part_whole(gtp_results):
    endpoints = _endpoints(gtp_results[(True, False)], "GTP")
    assert endpoints
    assert {endpoint.kind for endpoint in endpoints} == {MoleculeKind.LIGAND}
    assert {endpoint.part for endpoint in endpoints} == {"whole"}


def test_label_map_is_carried_on_the_ligand_endpoint(gtp_pdb):
    result = _analyze_quietly(ContactAnalyzer(), str(gtp_pdb), ligands={"GTP": "LIG"})
    assert {endpoint.attributes.get("ligand_label") for endpoint in _endpoints(result, "GTP")} == {"LIG"}


def test_ligand_contacts_under_several_parts_become_one():
    from kinship.contacts.selections import mark_ligand_endpoints

    def contact(ligand_part, distance):
        return Interaction(
            Endpoint.from_residue("LIG", 300, chain="A", part=ligand_part),
            Endpoint.from_residue("ALA", 10, chain="A", part="sc"),
            InteractionType.VDW,
            distance=distance,
        )

    result = ContactResult(
        interactions=[contact("mc", 3.9), contact("sc", 3.4), contact("wc", 4.1)],
        scores=pd.DataFrame({"mc": [1.0, 0.0, 0.0], "sc": [0.0, 0.2, 0.0], "wc": [0.0, 0.5, 0.0]}),
    )
    merged = mark_ligand_endpoints(result, {("LIG", 300): {"A"}}, {})
    assert merged.n_interactions == 1
    ligand = merged.interactions[0].endpoint1
    assert (ligand.kind, ligand.part) == (MoleculeKind.LIGAND, "whole")
    assert merged.interactions[0].distance == pytest.approx(3.4)
    assert merged.scores.iloc[:, 0].tolist() == [1.0, 0.5, 0.0]


# --- Fast-path contact types ----------------------------------------------------


@pytest.mark.parametrize("water_mode", ["individual", "clustered"])
def test_aromatic_contact_with_a_strong_contact_score_is_kept(water_mode):
    """Clustered mode used to drop aromatic pairs that also had a strong contact score."""
    from MDAnalysis import Universe

    from kinship.contacts.fast.hits import PairTrace
    from kinship.contacts.fast.result_builder import build_fast_result

    import io

    pdb = io.StringIO(
        _pdb_line(1, "CG", "PHE", 1, (0.0, 0.0, 0.0), "C")
        + _pdb_line(2, "CG", "TYR", 5, (4.0, 0.0, 0.0), "C")
        + "END\n"
    )
    universe = Universe(pdb, format="PDB")
    trace = PairTrace(1.0, 3.8, np.array([1.0, 1.0], dtype=np.float32))

    class _Analyzer:
        class scorer:
            name = "sigmoid"

    result = build_fast_result(
        analyzer=_Analyzer(),
        universe=universe,
        source_file="aromatic.pdb",
        first_res=1,
        last_res=5,
        n_frames=2,
        stride=1,
        trajectory_length=2,
        include_waters=water_mode == "clustered",
        water_mode=water_mode,
        residue_names={1: "PHE", 5: "TYR"},
        protein_resids=np.array([1, 5]),
        hbond_map={},
        all_contact_scores={(1, 5): trace},
        clustered_contact_scores={},
        clustered_pair_to_water_resids={},
        clustered_hbond_pairs=set(),
        cluster_centers_dict={},
        pipi_detections={(1, 5): PairTrace(1.0, 3.8, np.array([1.0, 1.0], dtype=np.float32))},
        catpi_detections={},
    )
    assert [item.interaction_type for item in result.interactions] == [InteractionType.PI_PI]
    assert result.scores.iloc[:, 0].tolist() == [1.0, 1.0]


GROMACS_NAMES = {
    "LYSH": "K", "LYSN": "K", "CYSH": "C", "CYS2": "C", "ASPH": "D", "GLUH": "E",
    "HISA": "H", "HISB": "H", "HISD": "H", "HISE": "H", "HISH": "H",
}


def test_gromacs_residue_names_are_protein():
    from kinship.alignment.sequence_utils import three_to_one_letter
    from kinship.chemistry import DEFAULT_CHEMISTRY
    from kinship.contacts.fast.classification import classify_fast_pair

    for name in GROMACS_NAMES:
        assert DEFAULT_CHEMISTRY.kind_for(name) == MoleculeKind.PROTEIN, name
    assert three_to_one_letter(list(GROMACS_NAMES)) == "".join(GROMACS_NAMES.values())

    def kind(first, second):
        return classify_fast_pair(1, 9, first, second, set())

    # Charged forms pair with acids; neutral forms do not.
    assert kind("LYSH", "ASP") == InteractionType.SALT_BRIDGE
    assert kind("HISH", "GLU") == InteractionType.SALT_BRIDGE
    for neutral in ("LYSN", "HISA", "HISD"):
        assert kind(neutral, "ASP") != InteractionType.SALT_BRIDGE
    assert kind("LYS", "ASPH") != InteractionType.SALT_BRIDGE
    assert kind("ARG", "GLUH") != InteractionType.SALT_BRIDGE
    assert kind("CYSH", "LEU") == InteractionType.HYDROPHOBIC
    assert kind("CYS2", "LEU") == InteractionType.HYDROPHOBIC


def test_residue_role_tables_agree_with_the_registry():
    """A residue name added to a registry role must also be in that detector's atom table."""
    from kinship.chemistry.registry import (
        CATIONIC_RESIDUES,
        HISTIDINE_RESIDUES,
        SALT_NEGATIVE_RESIDUES,
        SALT_POSITIVE_RESIDUES,
    )
    from kinship.contacts.detectors.cation_pi import CAT_PI_RES_ATOMS_CATION, CAT_PI_RES_ATOMS_PI
    from kinship.contacts.detectors.hbond import (
        SC_HBOND_RES_ATOMS_ACCEPTOR,
        SC_HBOND_RES_ATOMS_DONOR,
    )
    from kinship.contacts.detectors.pi_pi import PI_PI_RES_ATOMS
    from kinship.contacts.detectors.salt_bridge import SB_RES_ATOMS_NEGATIVE, SB_RES_ATOMS_POSITIVE
    from kinship.contacts.hydrogen_utils import SIDECHAIN_H_DONORS

    assert SALT_POSITIVE_RESIDUES <= set(SB_RES_ATOMS_POSITIVE)
    assert SALT_NEGATIVE_RESIDUES <= set(SB_RES_ATOMS_NEGATIVE)
    assert CATIONIC_RESIDUES <= set(CAT_PI_RES_ATOMS_CATION)
    for table in (
        PI_PI_RES_ATOMS,
        CAT_PI_RES_ATOMS_PI,
        SC_HBOND_RES_ATOMS_ACCEPTOR,
        SC_HBOND_RES_ATOMS_DONOR,
        SIDECHAIN_H_DONORS,
    ):
        assert HISTIDINE_RESIDUES <= set(table)
    for name in ("LYSH", "LYSN", "CYSH", "ASPH", "GLUH"):
        assert name in SC_HBOND_RES_ATOMS_DONOR and name in SIDECHAIN_H_DONORS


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


def test_apnet_contacts_through_different_atoms_are_one_contact():
    first = _sapt_result("O1G").to_contact_result()
    second = _sapt_result("O2G").to_contact_result()
    assert first.interactions[0].key == second.interactions[0].key


def test_apnet_contacts_use_the_real_ligand_residue():
    ligand = _sapt_result("O1G").to_contact_result().interactions[0].endpoint1
    assert (ligand.name, ligand.number, ligand.chain) == ("GTP", 179, "A")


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


def test_filter_by_occupancy_on_a_merged_result():
    filtered = _merged_trajectory().filter_by_occupancy(0.5)
    assert filtered.n_interactions == 2


def test_filter_by_type_on_a_merged_result():
    filtered = _merged_trajectory().filter_by_type([InteractionType.HBOND])
    assert filtered.n_interactions == 1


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
    kif = KIFNetwork.from_result(result, target)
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


def test_aligned_kin_does_not_match_a_ligand_to_a_protein_residue():
    lysine = Endpoint.from_residue("LYS", 2, chain="A")
    kin = _aligned_kin({
        "with_ligand": [Interaction(_ligand_endpoint("LIG", 1), lysine, InteractionType.HBOND)],
        "protein": [Interaction(Endpoint.from_residue("ALA", 1, chain="A"), lysine, InteractionType.HBOND)],
    })
    assert kin.find_conserved_interactions(min_conservation=1.0) == []


def test_aligned_kin_conserves_a_ligand_contact_across_numbering():
    kin = _aligned_kin({
        "first": [Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 2, chain="A"),
                              InteractionType.HBOND)],
        "second": [Interaction(_ligand_endpoint("ATP", 301), Endpoint.from_residue("LYS", 2, chain="A"),
                               InteractionType.HBOND)],
    })
    assert len(kin.find_conserved_interactions(min_conservation=1.0)) == 1


def test_watcon_classifies_water_ligand_edges():
    from kinship.watcon.analysis import classify_edge

    edge = Interaction(
        _ligand_endpoint("ATP", 300),
        Endpoint.from_residue("HOH", 10, chain="W"),
        InteractionType.HBOND,
    )
    assert classify_edge(edge) == "water-ligand"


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


# --- Ligand and nucleic-acid atom roles in the detectors -----------------------


def _polar(radius, degrees, z=0.0):
    angle = np.radians(degrees)
    return (radius * np.cos(angle), radius * np.sin(angle), z)


def _toward(start, end, length):
    start, end = np.asarray(start), np.asarray(end)
    return tuple(start + length * (end - start) / np.linalg.norm(end - start))


def _drug_like_ligand(resid=300):
    """A benzene ring with a carboxylate, an aminomethyl (NH3+), and a chlorine.

    C1–C6 form the ring in the xy plane; C7 carries O1/O2; C8–N1 is the
    ammonium arm on C2; CL is on C4.
    """
    n1 = _polar(4.37, 60)
    atoms = [(f"C{k + 1}", _polar(1.39, 60 * k), "C") for k in range(6)]
    atoms += [
        ("C7", _polar(2.89, 0), "C"),
        ("O1", (3.515, 1.083, 0.0), "O"),
        ("O2", (3.515, -1.083, 0.0), "O"),
        ("C8", _polar(2.90, 60), "C"),
        ("H81", _polar(2.90, 60, 1.09), "H"),
        ("H82", _polar(2.90, 60, -1.09), "H"),
        ("N1", n1, "N"),
        ("HN1", _polar(5.38, 60), "H"),
        ("HN2", (n1[0], n1[1], 1.01), "H"),
        ("HN3", (n1[0], n1[1], -1.01), "H"),
        ("H3", _polar(2.47, 120), "H"),
        ("CL", _polar(3.13, 180), "Cl"),
        ("H5", _polar(2.47, 240), "H"),
        ("H6", _polar(2.47, 300), "H"),
    ]
    return [(name, "LIG", resid, xyz, element, "HETATM") for name, xyz, element in atoms]


def _drug_like_complex():
    """The ligand with one protein partner per interaction type."""
    o1 = (3.515, 1.083, 0.0)
    # THR 25 OG1 3.0 Å from CL on the C4–CL axis; CL···OG1–CB is 120°.
    thr25_og1 = (-6.13, 0.0, 0.0)
    lys13_nz = (6.3, 0.0, 0.0)
    asp17_od1 = _polar(7.2, 60)
    phe_ring = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
    return _drug_like_ligand() + [
        # PHE 5 stacked 3.7 Å above the ring
        ("CA", "PHE", 5, (3.9, 1.0, 3.7), "C"),
        ("CB", "PHE", 5, (2.9, 0.0, 3.7), "C"),
        *[(name, "PHE", 5, _polar(1.39, 60 * k, 3.7), "C") for k, name in enumerate(phe_ring)],
        # LYS 9 NZ 3.6 Å below the ring center: cation–π
        ("CA", "LYS", 9, (0.0, 1.5, -7.5), "C"),
        ("CE", "LYS", 9, (0.0, 0.0, -5.1), "C"),
        ("NZ", "LYS", 9, (0.0, 0.0, -3.6), "N"),
        ("HZ1", "LYS", 9, (0.95, 0.0, -3.25), "H"),
        ("HZ2", "LYS", 9, (-0.48, 0.82, -3.25), "H"),
        ("HZ3", "LYS", 9, (-0.48, -0.82, -3.25), "H"),
        # LYS 13 NZ 3.0 Å from carboxylate O1, one H pointing at it
        ("CA", "LYS", 13, (10.0, 1.0, 0.0), "C"),
        ("CE", "LYS", 13, (7.8, 0.0, 0.0), "C"),
        ("NZ", "LYS", 13, lys13_nz, "N"),
        ("HZ1", "LYS", 13, _toward(lys13_nz, o1, 1.01), "H"),
        ("HZ2", "LYS", 13, (6.6, -0.5, 0.85), "H"),
        ("HZ3", "LYS", 13, (6.6, -0.5, -0.85), "H"),
        # ASP 17 OD1 2.8 Å from the ammonium N1, on the line of HN1
        ("CA", "ASP", 17, (5.0, 9.0, 0.0), "C"),
        ("CG", "ASP", 17, _polar(8.45, 60), "C"),
        ("OD1", "ASP", 17, asp17_od1, "O"),
        ("OD2", "ASP", 17, (5.3, 7.0, 0.0), "O"),
        # LEU 21 CD1 3.5 Å from ring carbons C5 and C6
        ("CA", "LEU", 21, (-1.0, -8.3, 0.5), "C"),
        ("CB", "LEU", 21, (-1.0, -6.8, 0.8), "C"),
        ("CG", "LEU", 21, (0.0, -6.0, 0.5), "C"),
        ("CD1", "LEU", 21, (0.0, -4.6, 0.0), "C"),
        ("CD2", "LEU", 21, (1.2, -6.6, 0.0), "C"),
        ("CA", "THR", 25, (-7.6, 2.6, 0.0), "C"),
        ("CB", "THR", 25, (-6.845, 1.238, 0.0), "C"),
        ("OG1", "THR", 25, thr25_og1, "O"),
        ("HG1", "THR", 25, (-6.61, -0.831, 0.0), "H"),
    ]


EXPECTED_PARTNER_TYPES = {
    ("PHE", 5): InteractionType.PI_PI,
    ("LYS", 9): InteractionType.CATION_PI,
    ("LYS", 13): InteractionType.SALT_BRIDGE,
    ("ASP", 17): InteractionType.SALT_BRIDGE,
    ("LEU", 21): InteractionType.HYDROPHOBIC,
    ("THR", 25): InteractionType.HALOGEN_BOND,
}


def _partner_types(result, ligand="LIG"):
    found = {}
    for interaction in result.interactions:
        ends = (interaction.endpoint1, interaction.endpoint2)
        if ligand not in (end.name for end in ends):
            continue
        partner = next(end for end in ends if end.name != ligand)
        found.setdefault((partner.name, partner.number), set()).add(interaction.interaction_type)
    return found


def test_ligand_atom_roles():
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import perceive_ligand

    universe = Universe(io_pdb(_drug_like_ligand()), format="PDB")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        roles = perceive_ligand(universe.residues[0])
    assert roles.kind == MoleculeKind.LIGAND
    assert dict(roles.donor_hydrogens) == {"N1": ("HN1", "HN2", "HN3")}
    assert roles.acceptors == {"O1", "O2"}
    assert roles.positive_atoms == {"N1"}
    assert roles.negative_atoms == {"O1", "O2"}
    assert [set(ring) for ring in roles.aromatic_rings] == [{"C1", "C2", "C3", "C4", "C5", "C6"}]
    assert roles.hydrophobic_atoms == {"C1", "C2", "C3", "C5", "C6", "CL"}
    assert roles.halogen_donors == (("CL", "C4"),)
    assert not roles.metal_atoms


def test_gtp_atom_roles(gtp_pdb):
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import perceive_ligand

    roles = perceive_ligand(Universe(str(gtp_pdb)).select_atoms("resname GTP").residues[0])
    # Terminal phosphate oxygens without hydrogen; O1G carries one in this file.
    assert roles.negative_atoms == {"O1A", "O2A", "O1B", "O2B", "O2G", "O3G"}
    assert "O1G" in roles.donors
    assert {frozenset(ring) for ring in roles.aromatic_rings} == {
        frozenset({"N9", "C8", "N7", "C5", "C4"}),
        frozenset({"N1", "C2", "N3", "C4", "C5", "C6"}),
    }
    assert {"O6", "N7", "N3"} <= roles.acceptors


def io_pdb(atoms):
    import io

    return io.StringIO(
        "".join(_pdb_line(index + 1, *atom) for index, atom in enumerate(atoms)) + "END\n"
    )


def test_ligand_atom_role_problems_are_reported():
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import perceive_ligand

    duplicate = [atom for atom in _drug_like_ligand() if atom[0] != "C2"]
    duplicate = [("C1", *atom[1:]) if atom[0] == "C3" else atom for atom in duplicate]
    with pytest.raises(ValueError, match="duplicate atom names"):
        perceive_ligand(Universe(io_pdb(duplicate), format="PDB").residues[0])

    no_hydrogens = [atom for atom in _drug_like_ligand() if atom[4] != "H"]
    with pytest.warns(UserWarning, match="no hydrogen atoms"):
        perceive_ligand(Universe(io_pdb(no_hydrogens), format="PDB").residues[0])

    charged = Universe(io_pdb(_drug_like_ligand()), format="PDB")
    charges = np.zeros(charged.atoms.n_atoms)
    charges[0] = 1.0
    charged.add_TopologyAttr("charges", charges)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        perceive_ligand(charged.residues[0])
    assert any("net charge of +0" in str(item.message) and "sum to +1" in str(item.message)
               for item in caught)


def test_detectors_type_each_ligand_partner(tmp_path):
    pdb = _write_pdb(tmp_path / "complex.pdb", _drug_like_complex())
    result = _analyze_quietly(ContactAnalyzer(), str(pdb), ligands=["LIG"])
    found = _partner_types(result)
    for partner, expected in EXPECTED_PARTNER_TYPES.items():
        assert expected in found.get(partner, set()), (partner, found.get(partner))
    # The ammonium donates to ASP 17 and LYS 13 donates to the carboxylate.
    assert InteractionType.HBOND in found[("ASP", 17)]
    assert InteractionType.HBOND in found[("LYS", 13)]


def test_fast_and_detailed_paths_agree_on_ligand_contact_types(tmp_path):
    from MDAnalysis import Universe, Writer

    pdb = _write_pdb(tmp_path / "complex.pdb", _drug_like_complex())
    dcd = tmp_path / "complex.dcd"
    universe = Universe(str(pdb))
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for shift in (0.0, 0.02):
            universe.atoms.positions = universe.atoms.positions + shift
            writer.write(universe.atoms)

    def run(fast):
        loaded = Universe(str(pdb), str(dcd))
        loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return ContactAnalyzer()._analyze_universe(
                loaded, str(pdb), trajectory=str(dcd), fast=fast, ligands=["LIG"]
            )

    fast_result, detailed_result = run(True), run(False)
    fast = _partner_types(fast_result)
    detailed = _partner_types(detailed_result)
    for partner, expected in EXPECTED_PARTNER_TYPES.items():
        assert fast.get(partner) == {expected}, (partner, fast.get(partner))
        assert fast[partner] <= detailed[partner]

    # The geometric detectors report the parts that formed the contact on both paths.
    def parts(result):
        found = {}
        for interaction in result.interactions:
            ends = {end.name: end for end in (interaction.endpoint1, interaction.endpoint2)}
            if "LIG" not in ends:
                continue
            partner = next(end for name, end in ends.items() if name != "LIG")
            found.setdefault((partner.name, partner.number, interaction.interaction_type), set()).add(
                (ends["LIG"].part, partner.part)
            )
        return found

    fast_parts, detailed_parts = parts(fast_result), parts(detailed_result)
    for partner in (("PHE", 5), ("LYS", 9), ("THR", 25)):
        key = (*partner, EXPECTED_PARTNER_TYPES[partner])
        assert len(fast_parts[key]) == 1 and fast_parts[key] <= detailed_parts[key], (
            key, fast_parts[key], detailed_parts[key]
        )
    assert all(ligand == "whole" for found in fast_parts.values() for ligand, _ in found)


def _protein_dna_complex():
    """One adenosine with a lysine at its phosphate and a phenylalanine stacked on the base."""
    hexagon = ["N1", "C2", "N3", "C4", "C5", "C6"]
    op1 = (8.9, 1.0, 0.0)
    nz = (11.6, 1.8, 0.0)
    return [
        ("P", "DA", 1, (8.0, 0.0, 0.0), "P"),
        ("OP1", "DA", 1, op1, "O"),
        ("OP2", "DA", 1, (8.9, -1.0, 0.0), "O"),
        ("C4'", "DA", 1, (5.0, 0.0, 1.0), "C"),
        *[("DA", name, _polar(1.39, 60 * k)) for k, name in enumerate(hexagon)],
        ("N9", "DA", 1, (-2.3, -1.6, 0.0), "N"),
        ("C8", "DA", 1, (-2.6, -0.3, 0.0), "C"),
        ("N7", "DA", 1, (-1.8, 0.6, 0.0), "N"),
        ("N6", "DA", 1, _polar(2.75, 300), "N"),
        ("CA", "LYS", 30, (14.0, 3.0, 0.0), "C"),
        ("NZ", "LYS", 30, nz, "N"),
        ("HZ1", "LYS", 30, _toward(nz, op1, 1.01), "H"),
        ("CA", "PHE", 40, (-3.0, 3.0, 3.6), "C"),
        *[("PHE", name, _polar(1.39, 60 * k, 3.6))
          for k, name in enumerate(["CG", "CD1", "CE1", "CZ", "CE2", "CD2"])],
    ]


def _expand(atoms):
    """Accept (resname, name, xyz) shorthand for ring atoms."""
    expanded = []
    for atom in atoms:
        if len(atom) == 3:
            resname, name, xyz = atom
            resid = 1 if resname == "DA" else 40
            expanded.append((name, resname, resid, xyz, name[0]))
        else:
            expanded.append(atom)
    return expanded


def test_protein_nucleic_contacts_are_typed(tmp_path):
    pdb = _write_pdb(tmp_path / "protein_dna.pdb", _expand(_protein_dna_complex()))
    result = _analyze_quietly(ContactAnalyzer(), str(pdb))
    found = {}
    parts = {}
    for interaction in result.interactions:
        ends = {end.name: end for end in (interaction.endpoint1, interaction.endpoint2)}
        if "DA" in ends and len(ends) == 2:
            partner = next(name for name in ends if name != "DA")
            found.setdefault(partner, set()).add(interaction.interaction_type)
            parts[(partner, interaction.interaction_type)] = ends["DA"].part
    assert {InteractionType.SALT_BRIDGE, InteractionType.HBOND} <= found["LYS"]
    assert InteractionType.PI_PI in found["PHE"]
    # The phosphate is backbone; the base ring is the base.
    assert parts[("LYS", InteractionType.SALT_BRIDGE)] == "bb"
    assert parts[("PHE", InteractionType.PI_PI)] == "bs"


@pytest.mark.parametrize(
    "water, oxygen, hydrogens",
    [
        ("HOH", "O", ("H1", "H2")),
        ("WAT", "O", ("H1", "H2")),
        ("TIP4", "OW", ("HW1", "HW2")),
        ("SPC", "O", ("HW1", "HW2")),
        ("SOL", "OW", ("HW1", "HW2")),
        ("TIP3", "OH2", ("H1", "H2")),  # CHARMM TIP3P
    ],
)
def test_every_default_water_name_donates_hydrogen_bonds(tmp_path, water, oxygen, hydrogens):
    """Every default water name and force-field oxygen name donates.

    The detailed H-bond tables used to let only WAT, SOL, and TIP3 donate, and
    CHARMM's OH2 oxygen was not a water donor or acceptor at all.
    """
    pdb = _write_pdb(tmp_path / "water_donor.pdb", [
        ("CA", "ALA", 1, (0.0, 0.0, 0.0), "C"),
        ("C", "ALA", 1, (1.5, 0.0, 0.0), "C"),
        ("O", "ALA", 1, (2.0, 1.2, 0.0), "O"),
        (oxygen, water, 10, (2.0, 4.1, 0.0), "O", "HETATM"),
        (hydrogens[0], water, 10, (2.0, 3.14, 0.0), "H", "HETATM"),
        (hydrogens[1], water, 10, (2.9, 4.4, 0.0), "H", "HETATM"),
    ])
    result = _analyze_quietly(ContactAnalyzer(), str(pdb), include_waters=True)
    hbonds = [item for item in result.interactions if item.interaction_type == InteractionType.HBOND]
    assert len(hbonds) == 1
    alanine = next(end for end in (hbonds[0].endpoint1, hbonds[0].endpoint2) if end.name == "ALA")
    assert alanine.part == "mc"


# --- AP-Net contacts in ContactResult ------------------------------------------


def _geometric_with_ligand():
    """Geometric contacts of the named ligand GTP 179: one with protein, one with water."""
    ligand = Endpoint.from_residue("GTP", 179, chain="A", part="whole", kind=MoleculeKind.LIGAND)
    return ContactResult(
        interactions=[
            Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                        Endpoint.from_residue("GLY", 5, chain="A"), InteractionType.VDW),
            Interaction(ligand, Endpoint.from_residue("ALA", 18, chain="A"), InteractionType.VDW),
            Interaction(ligand, Endpoint.from_residue("HOH", 400, chain="A"), InteractionType.HBOND),
        ],
        scores=pd.DataFrame({"pp": [1.0, 0.0, 1.0], "lp": [1.0, 1.0, 1.0], "lw": [0.0, 1.0, 1.0]}),
        scoring_type="sigmoid",
    )


def _summary(result):
    return {
        tuple(sorted(f"{end.name}{end.number}" for end in (item.endpoint1, item.endpoint2)))
        for item in result.interactions
    }


@pytest.mark.parametrize("apnet_first", [False, True])
def test_apnet_contacts_replace_geometric_ligand_protein_contacts(apnet_first):
    geometric = _geometric_with_ligand()
    apnet = _sapt_result("O1G", frames=3).to_contact_result()
    merged = apnet.merge(geometric) if apnet_first else geometric.merge(apnet)

    assert _summary(merged) == {("ALA1", "GLY5"), ("GTP179", "HOH400"), ("GTP179", "LYS16")}
    assert {end.node_id() for end in _endpoints(merged, "GTP")} == {"GTP-179-A"}
    # The geometric side keeps its scores; the AP-Net contact is presence per frame.
    by_pair = dict(zip(map(lambda item: _summary(ContactResult([item])).pop(), merged.interactions),
                       merged.scores.T.values.tolist()))
    assert by_pair[("ALA1", "GLY5")] == [1.0, 0.0, 1.0]
    assert by_pair[("GTP179", "HOH400")] == [0.0, 1.0, 1.0]
    assert by_pair[("GTP179", "LYS16")] == [1.0, 1.0, 1.0]
    assert merged.scoring_type == "sigmoid"

    energies = merged.get_score_channel("sapt_energy")
    lysine = next(item for item in merged.interactions if "LYS" in (item.endpoint1.name, item.endpoint2.name))
    assert energies[lysine.key.to_token()].tolist() == [-3.0, -3.0, -3.0]
    others = [item.key.to_token() for item in merged.interactions if item is not lysine]
    assert energies[others].isna().all().all()


def test_single_structure_apnet_result_keeps_energies_as_a_channel():
    contacts = _sapt_result("O1G", protein_atom="N").to_contact_result()
    assert contacts.scores is None
    (contact,) = contacts.interactions
    lysine = contact.endpoint2
    assert (lysine.part, lysine.atom) == ("mc", None)
    assert contact.metadata["ligand_atoms"] == ["O1G"]
    assert contact.metadata["protein_atom"] == "N"
    assert contacts.get_score_channel("sapt_energy").iloc[0, 0] == -3.0


def test_apnet_result_needs_a_ligand_residue_when_several_were_analyzed():
    result = _sapt_result("O1G")
    result.metadata["ligand_residue_ids"] = ["GTP-179-A", "GTP-179-B"]
    with pytest.raises(ValueError, match="ligand_residue="):
        result.to_contact_result()
    ligand = result.to_contact_result(ligand_residue="GTP-179-B").interactions[0].endpoint1
    assert ligand.node_id() == "GTP-179-B"


def test_apnet_dash_runs_between_the_contact_atoms(tmp_path):
    from kinship.visualization import export_interactions_to_pymol

    output = tmp_path / "apnet.pml"
    export_interactions_to_pymol(_sapt_result("O1G").to_contact_result().interactions, output)
    script = output.read_text()
    assert 'resi 179 and chain A and resn GTP and name "O1G"' in script
    assert 'resi 16 and chain A and resn LYS and name "NZ"' in script
    assert "lig_GTP_179" not in script


def test_contact_analyzer_no_longer_runs_apnet():
    from kinship.ligand.ligand_analyzer import LigandInteractionResult

    assert not hasattr(ContactAnalyzer, "analyze_complex")
    assert not hasattr(LigandInteractionResult, "to_interaction_network")


def test_custom_water_names_work_in_contacts_and_watcon(tmp_path):
    """A water name passed in water_names donates, accepts, and counts as a WatCon water."""
    from kinship.watcon.watcon_network import WatConNetwork

    pdb = _write_pdb(tmp_path / "custom_water.pdb", [
        ("CA", "ALA", 1, (0.0, 0.0, 0.0), "C"),
        ("C", "ALA", 1, (1.5, 0.0, 0.0), "C"),
        ("O", "ALA", 1, (2.0, 1.2, 0.0), "O"),
        ("OW", "T3P", 10, (2.0, 4.1, 0.0), "O", "HETATM"),
        ("HW1", "T3P", 10, (2.0, 3.14, 0.0), "H", "HETATM"),
        ("HW2", "T3P", 10, (2.9, 4.4, 0.0), "H", "HETATM"),
    ])
    result = _analyze_quietly(
        ContactAnalyzer(), str(pdb), include_waters=True, water_names=["T3P"]
    )
    hbonds = [item for item in result.interactions if item.interaction_type == InteractionType.HBOND]
    assert len(hbonds) == 1
    water = next(end for end in (hbonds[0].endpoint1, hbonds[0].endpoint2) if end.name == "T3P")
    assert water.is_water

    network = WatConNetwork()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        network.add_structure("s", topology=str(pdb), water_names=["T3P"])
    assert len(network.water_coordinates["s"]) == 1


# --- Including and excluding ligands in the networks ---------------------------


def test_networks_drop_ligand_contacts_on_request(gtp_pdb):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kin.add_structure("named", topology=str(gtp_pdb), ligands=["GTP"])
    without = kin.without_ligands()
    assert _endpoints(kin.results["named"], "GTP")
    assert not _endpoints(without.results["named"], "GTP")
    assert without.results["named"].n_interactions == (
        kin.results["named"].n_interactions - len(_keys(kin.results["named"], "GTP"))
    )


def test_kif_without_ligands_recomputes_importance():
    rng = np.random.default_rng(1)
    target = rng.normal(size=30)
    result = ContactResult(
        interactions=[
            Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                        Endpoint.from_residue("GLY", 5, chain="A"), InteractionType.VDW),
            Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 16, chain="A"),
                        InteractionType.HBOND),
        ],
        scores=pd.DataFrame({"a": rng.random(30), "b": (target > 0).astype(float)}),
        scoring_type="sigmoid",
    )
    kif = KIFNetwork.from_result(result, target)
    kif.calculate_importance_scores()
    assert "ATP-300-A" in kif.calculate_residue_importance()
    trimmed = kif.without_ligands()
    assert trimmed.importance_scores is None
    assert "ATP-300-A" not in trimmed.calculate_residue_importance()
    assert kif.importance_scores is not None  # the original is unchanged


def test_aligned_kin_projects_a_ligand_contact_onto_the_other_structure():
    lysine = Endpoint.from_residue("LYS", 2, chain="A")
    kin = _aligned_kin({
        "first": [Interaction(_ligand_endpoint("ATP", 300), lysine, InteractionType.HBOND)],
        "second": [
            Interaction(_ligand_endpoint("ATP", 301), Endpoint.from_residue("ALA", 1, chain="A"),
                        InteractionType.VDW),
        ],
    })
    (missing,) = kin.find_missing_interactions("second", min_conservation=0.5)
    ligand = next(end for end in (missing.endpoint1, missing.endpoint2) if end.kind == MoleculeKind.LIGAND)
    assert (ligand.name, ligand.number) == ("ATP", 301)
    shared = {(contact.msa_pos1, contact.msa_pos2) for contact in kin.shared_contacts(min_structures=1)}
    # MSA columns are 1-based: LYS 2 and ALA 1.
    assert shared == {(2, ("ligand", "ATP")), (1, ("ligand", "ATP"))}


def test_aligned_subtract_keeps_ligand_contacts_by_label():
    kin = _aligned_kin({
        "bound": [
            Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 2, chain="A"),
                        InteractionType.HBOND),
            Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                        Endpoint.from_residue("SER", 4, chain="A"), InteractionType.HBOND),
        ],
        "other": [
            Interaction(Endpoint.from_residue("ALA", 1, chain="A"),
                        Endpoint.from_residue("SER", 4, chain="A"), InteractionType.HBOND),
        ],
    })
    difference = kin.subtract("bound", "other")
    assert [(item["msa_pos1"], item["msa_pos2"]) for item in difference.contacts] == [
        (2, ("ligand", "ATP"))
    ]


def test_aligned_kin_pymol_draws_ligand_dashes_to_the_ligand(tmp_path):
    kin = _aligned_kin({
        name: [Interaction(_ligand_endpoint("ATP", number), Endpoint.from_residue("LYS", 2, chain="A"),
                           InteractionType.HBOND)]
        for name, number in (("first", 300), ("second", 301))
    })
    interactions_path, _residues = kin.visualize(
        str(tmp_path / "conserved.pml"), structure="second", min_conservation=1.0
    )
    script = interactions_path.read_text()
    assert "pseudoatom lig_ATP_301_A, resi 301 and resn ATP and chain A and not name H*" in script
    assert "distance interaction1, resi 2 and chain A and resn LYS and name CA, lig_ATP_301_A" in script


def test_aligned_kin_keeps_ligand_copies_in_different_chains_apart(tmp_path):
    def copy(chain):
        return Interaction(
            Endpoint.from_residue("ATP", 401, chain=chain, part="whole", kind=MoleculeKind.LIGAND),
            Endpoint.from_residue("LYS", 2, chain=chain),
            InteractionType.HBOND,
        )

    main = Interaction(Endpoint.from_residue("ALA", 1, chain="A"), Endpoint.from_residue("LYS", 2, chain="A"),
                       InteractionType.HBOND)
    kin = _aligned_kin({"dimer": [main, copy("A"), copy("B")], "monomer": [copy("A")]})
    positions = {(contact.msa_pos1, contact.msa_pos2): contact for contact in kin.shared_contacts(1)}
    assert positions[(2, ("ligand", "ATP"))].structures == {"dimer", "monomer"}
    assert positions[(2, ("ligand", "ATP", "B"))].structures == {"dimer"}

    interactions_path, _residues = kin.visualize(
        str(tmp_path / "dimer.pml"), structure="dimer", min_conservation=0.0
    )
    script = interactions_path.read_text()
    assert "pseudoatom lig_ATP_401_A, resi 401 and resn ATP and chain A" in script
    assert "pseudoatom lig_ATP_401_B, resi 401 and resn ATP and chain B" in script


def test_aligned_kin_matches_a_single_ligand_copy_whatever_its_chain():
    def structure(chain):
        return [Interaction(
            Endpoint.from_residue("ATP", 401, chain=chain, part="whole", kind=MoleculeKind.LIGAND),
            Endpoint.from_residue("LYS", 2, chain=chain),
            InteractionType.HBOND,
        )]

    kin = _aligned_kin({"first": structure("A"), "second": structure("B")})
    (contact,) = kin.shared_contacts()
    assert contact.msa_pos2 == ("ligand", "ATP")
    assert contact.structures == {"first", "second"}


def test_aligned_kin_projects_a_ligand_copy_onto_the_same_chain_copy():
    def copy(chain, number):
        return Interaction(
            Endpoint.from_residue("ATP", number, chain=chain, part="whole", kind=MoleculeKind.LIGAND),
            Endpoint.from_residue("LYS", 2, chain="A"),
            InteractionType.HBOND,
        )

    main = Interaction(Endpoint.from_residue("ALA", 1, chain="A"), Endpoint.from_residue("LYS", 2, chain="A"),
                       InteractionType.HBOND)
    kin = _aligned_kin({
        "first": [main, copy("A", 401), copy("B", 402)],
        "second": [main, copy("A", 501), copy("C", 502)],
    })
    projected = [
        interaction for interaction in kin.find_conserved_interactions(0.5, structure="second")
        if interaction.metadata["msa_pos2"] == ("ligand", "ATP", "B")
    ]
    assert projected == []  # "second" has no chain-B copy to project onto
    (main_copy,) = [
        interaction for interaction in kin.find_conserved_interactions(1.0, structure="second")
        if interaction.metadata["msa_pos2"] == ("ligand", "ATP")
    ]
    assert main_copy.endpoint2.node_id() == "ATP-501-A"


def test_fast_score_columns_are_interaction_tokens():
    """Every path names score columns by token, so filters and merges line up."""
    import io

    from MDAnalysis import Universe

    from kinship.contacts.fast.hits import PairTrace
    from kinship.contacts.fast.result_builder import build_fast_result

    universe = Universe(io.StringIO(
        _pdb_line(1, "CA", "ALA", 1, (0.0, 0.0, 0.0), "C", chain="A")
        + _pdb_line(2, "CA", "GLY", 5, (4.0, 0.0, 0.0), "C", chain="A")
        + "END\n"
    ), format="PDB")

    class _Analyzer:
        class scorer:
            name = "binary"

    traces = {
        pair: PairTrace(2.0, 3.8, np.array([1.0, 1.0], dtype=np.float32))
        for pair in ((1, 5),)
    }
    result = build_fast_result(
        analyzer=_Analyzer(), universe=universe, source_file="x.pdb", first_res=1, last_res=5,
        n_frames=2, stride=1, trajectory_length=2, include_waters=False, water_mode="individual",
        residue_names={1: "ALA", 5: "GLY"}, protein_resids=np.array([1, 5]), hbond_map={},
        all_contact_scores=traces, clustered_contact_scores={}, clustered_pair_to_water_resids={},
        clustered_hbond_pairs=set(), cluster_centers_dict={}, pipi_detections={},
        catpi_detections={},
    )
    assert list(result.scores.columns) == [item.key.to_token() for item in result.interactions]


def test_custom_water_names_in_the_ligand_parser(tmp_path):
    from kinship.ligand.ligand_analyzer import LigandInteractionAnalyzer

    pdb = tmp_path / "complex.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  LIG A  59       3.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  OW  T3P A  70       4.000   0.000   0.000  1.00  0.00           O\n"
        "END\n"
    )
    analyzer = LigandInteractionAnalyzer.__new__(LigandInteractionAnalyzer)
    analyzer.water_names = ("T3P",)
    _, protein, _ = analyzer._parse_pdb(pdb, "LIG", binding_site_radius=10.0)
    assert protein.residue_ids == ["ALA-1-A"]
    assert protein.excluded_residues == []


# --- Ligand copies, metals, prepped files ---------------------------------------


def test_fast_trajectory_rejects_ligands_sharing_a_number():
    from MDAnalysis import Universe

    from kinship.contacts.selections import check_fast_ligand_numbering

    universe = Universe(io_pdb([
        ("CA", "ALA", 1, (0.0, 0.0, 0.0), "C", "ATOM", "A"),
        ("C1", "ATP", 401, (5.0, 0.0, 0.0), "C", "HETATM", "A"),
        ("CA", "ALA", 1, (20.0, 0.0, 0.0), "C", "ATOM", "B"),
        ("C1", "ATP", 401, (25.0, 0.0, 0.0), "C", "HETATM", "B"),
    ]), format="PDB")
    ligands = universe.select_atoms("resname ATP").residues
    with pytest.raises(ValueError, match="share a number with each other"):
        check_fast_ligand_numbering(universe, ligands)


def test_metal_ion_is_a_metal_atom_without_warnings():
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import perceive_ligand

    ion = Universe(io_pdb([("MG", "MG", 178, (0.0, 0.0, 0.0), "MG", "HETATM")]), format="PDB")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chemistry = perceive_ligand(ion.residues[0])
    assert chemistry.metal_atoms == {"MG"}
    assert not chemistry.positive_atoms and not chemistry.donors



@pytest.mark.parametrize(
    "resname, name, element",
    [
        ("MG", "MG2+", "MG"),
        ("ZN2", "ZN2", "ZN"),
        ("FE2", "FE", "FE"),
        ("CO", "CO", "CO"),
        ("NA", "Na+", "NA"),
        ("K", "K+", "K"),
        ("SOD", "SOD", "NA"),
        ("POT", "POT", "K"),
        ("CAL", "CAL", "CA"),
        ("CES", "CES", "CS"),
    ],
)
def test_metal_ion_named_without_an_element(resname, name, element):
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import atom_element, perceive_ligand

    ion = Universe(io_pdb([(name, resname, 1, (0.0, 0.0, 0.0), "", "HETATM")]), format="PDB")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chemistry = perceive_ligand(ion.residues[0])
    assert atom_element(ion.atoms[0]) == element
    assert chemistry.metal_atoms == {name}


def _heme_core(element_column):
    """Fe at the center of four pyrrole nitrogens (NA to ND) at 2.0 Å, each bonded to a carbon."""
    atoms = [("FE", "HEM", 1, (0.0, 0.0, 0.0), "Fe")]
    for name, (x, y) in zip(("NA", "NB", "NC", "ND"), ((2.0, 0), (0, 2.0), (-2.0, 0), (0, -2.0))):
        atoms.append((name, "HEM", 1, (x, y, 0.0), "N"))
        atoms.append((f"C{name[1]}", "HEM", 1, (1.7 * x, 1.7 * y, 0.0), "C"))
    if not element_column:
        atoms = [(*atom[:4], "") for atom in atoms]
    return [(*atom, "HETATM") for atom in atoms]


@pytest.mark.parametrize("element_column", [True, False])
def test_metal_inside_a_ligand_is_found_by_name(element_column):
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import atom_element, perceive_ligand

    heme = Universe(io_pdb(_heme_core(element_column)), format="PDB")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chemistry = perceive_ligand(heme.residues[0])
    assert chemistry.metal_atoms == {"FE"}
    assert atom_element(heme.select_atoms("name NA")[0]) == "N"
    assert not [item for item in caught if "is read as" in str(item.message)]


def test_ambiguous_metal_name_without_an_element_warns():
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import perceive_ligand

    corrin = [("CO", *atom[1:]) if atom[0] == "FE" else atom for atom in _heme_core(False)]
    corrin = [(*atom[:2], "B12", *atom[3:]) for atom in corrin]
    with pytest.warns(UserWarning, match="atom CO has no element in the topology, so it is read as C"):
        chemistry = perceive_ligand(Universe(io_pdb(corrin), format="PDB").residues[0])
    assert not chemistry.metal_atoms

    corrin = [(*atom[:4], "Co" if atom[0] == "CO" else atom[4], atom[5]) for atom in _heme_core(True)]
    corrin = [("CO" if atom[0] == "FE" else atom[0], "B12", *atom[2:]) for atom in corrin]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chemistry = perceive_ligand(Universe(io_pdb(corrin), format="PDB").residues[0])
    assert chemistry.metal_atoms == {"CO"}
    assert not [item for item in caught if "is read as" in str(item.message)]

def _metal_site():
    """MG 400 with five partners: ASP 30 OD1, HIS 34 NE2 (ND1 protonated),
    GLY 42 backbone O, and water 500, each 2.1–2.2 Å away, plus LYS 38 NZ at
    2.6 Å, whose hydrogens leave it no lone pair.
    """
    return [
        ("MG", "MG", 400, (0.0, 0.0, 0.0), "Mg", "HETATM"),
        ("CA", "ASP", 30, (5.0, -1.0, 0.0), "C"),
        ("CG", "ASP", 30, (3.2, 0.7, 0.0), "C"),
        ("OD1", "ASP", 30, (2.1, 0.0, 0.0), "O"),
        ("OD2", "ASP", 30, (3.3, 1.95, 0.0), "O"),
        ("CA", "HIS", 34, (-1.5, 5.4, 0.0), "C"),
        ("CG", "HIS", 34, (-0.7, 4.1, 0.0), "C"),
        ("ND1", "HIS", 34, (0.7, 4.1, 0.0), "N"),
        ("HD1", "HIS", 34, (1.3, 4.9, 0.0), "H"),
        ("CD2", "HIS", 34, (-1.1, 2.9, 0.0), "C"),
        ("CE1", "HIS", 34, (1.1, 2.9, 0.0), "C"),
        ("NE2", "HIS", 34, (0.0, 2.2, 0.0), "N"),
        ("CA", "LYS", 38, (0.0, -6.5, 0.0), "C"),
        ("CE", "LYS", 38, (0.0, -4.1, 0.0), "C"),
        ("NZ", "LYS", 38, (0.0, -2.6, 0.0), "N"),
        ("HZ1", "LYS", 38, (0.95, -2.27, 0.0), "H"),
        ("HZ2", "LYS", 38, (-0.48, -2.27, 0.82), "H"),
        ("HZ3", "LYS", 38, (-0.48, -2.27, -0.82), "H"),
        ("N", "GLY", 42, (0.0, 3.0, 4.6), "N"),
        ("H", "GLY", 42, (0.0, 2.5, 5.4), "H"),
        ("CA", "GLY", 42, (0.0, 2.1, 3.5), "C"),
        ("C", "GLY", 42, (0.0, 0.7, 3.1), "C"),
        ("O", "GLY", 42, (0.0, 0.0, 2.1), "O"),
        ("O", "HOH", 500, (0.0, 0.0, -2.1), "O", "HETATM"),
        ("H1", "HOH", 500, (0.76, 0.0, -2.7), "H", "HETATM"),
        ("H2", "HOH", 500, (-0.76, 0.0, -2.7), "H", "HETATM"),
    ]


METAL_PARTNERS = {
    ("ASP", 30): ({InteractionType.METAL}, "sc"),
    ("HIS", 34): ({InteractionType.METAL}, "sc"),
    ("GLY", 42): ({InteractionType.METAL}, "mc"),
    ("HOH", 500): ({InteractionType.METAL}, None),
    ("LYS", 38): ({InteractionType.VDW}, None),
}


@pytest.mark.parametrize("fast", [False, True])
def test_metal_coordination_partners(tmp_path, fast):
    from MDAnalysis import Universe, Writer

    pdb = _write_pdb(tmp_path / "metal.pdb", _metal_site())
    dcd = tmp_path / "metal.dcd"
    universe = Universe(str(pdb))
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for shift in (0.0, 0.02):
            universe.atoms.positions = universe.atoms.positions + shift
            writer.write(universe.atoms)
    loaded = Universe(str(pdb), str(dcd))
    loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ContactAnalyzer()._analyze_universe(
            loaded, str(pdb), trajectory=str(dcd), fast=fast, ligands=["MG"],
            include_waters=True, water_shell_radius=None,
        )
    found = _partner_types(result, ligand="MG")
    for partner, (expected, part) in METAL_PARTNERS.items():
        assert found.get(partner) == expected, (partner, found.get(partner))
        if part is not None:
            (contact,) = [
                item for item in result.interactions
                if item.interaction_type == InteractionType.METAL
                and partner in {(end.name, end.number) for end in (item.endpoint1, item.endpoint2)}
            ]
            ends = {end.name: end.part for end in (contact.endpoint1, contact.endpoint2)}
            assert ends == {"MG": "whole", partner[0]: part}



@pytest.mark.parametrize("fast", [False, True])
def test_charmm_calcium_without_elements(tmp_path, fast):
    """A CHARMM-named Ca2+ (CAL) in a PDB with no element column has the Mg site's partners."""
    from MDAnalysis import Universe, Writer

    atoms = [
        ("CAL", "CAL", *atom[2:4], "", *atom[5:]) if atom[1] == "MG" else (*atom[:4], "", *atom[5:])
        for atom in _metal_site()
    ]
    pdb = _write_pdb(tmp_path / "calcium.pdb", atoms)
    dcd = tmp_path / "calcium.dcd"
    universe = Universe(str(pdb))
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for shift in (0.0, 0.02):
            universe.atoms.positions = universe.atoms.positions + shift
            writer.write(universe.atoms)
    loaded = Universe(str(pdb), str(dcd))
    loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ContactAnalyzer()._analyze_universe(
            loaded, str(pdb), trajectory=str(dcd), fast=fast, ligands=["CAL"],
            include_waters=True, water_shell_radius=None,
        )
    found = _partner_types(result, ligand="CAL")
    for partner, (expected, _) in METAL_PARTNERS.items():
        assert found.get(partner) == expected, (partner, found.get(partner))

@pytest.mark.parametrize("fast", [False, True])
def test_water_site_coordinating_a_metal_is_metal(tmp_path, fast):
    from MDAnalysis import Universe, Writer

    pdb = _write_pdb(tmp_path / "metal.pdb", _metal_site())
    dcd = tmp_path / "metal.dcd"
    universe = Universe(str(pdb))
    start = universe.atoms.positions.copy()
    rng = np.random.default_rng(0)
    with Writer(str(dcd), n_atoms=universe.atoms.n_atoms) as writer:
        for _ in range(20):
            universe.atoms.positions = start + rng.normal(0.0, 0.05, start.shape)
            writer.write(universe.atoms)
    loaded = Universe(str(pdb), str(dcd))
    loaded.add_TopologyAttr("charges", np.zeros(loaded.atoms.n_atoms))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = ContactAnalyzer()._analyze_universe(
            loaded, str(pdb), trajectory=str(dcd), fast=fast, ligands=["MG"],
            include_waters=True, water_mode="clustered", water_shell_radius=None,
            site_output=None, scratch_dir=str(tmp_path),
        )
    site_types = {
        types_key: types
        for types_key, types in _partner_types(result, ligand="MG").items()
        if types_key[0] == "WCL"
    }
    assert list(site_types.values()) == [{InteractionType.METAL}]


def test_metal_coordination_with_waters_without_hydrogens(tmp_path):
    atoms = [atom for atom in _metal_site() if atom[1] != "HOH" or atom[0] == "O"]
    pdb = _write_pdb(tmp_path / "metal_xray_water.pdb", atoms)
    result = _analyze_quietly(ContactAnalyzer(), str(pdb), ligands=["MG"], include_waters=True)
    assert _partner_types(result, ligand="MG")[("HOH", 500)] == {InteractionType.METAL}


def test_gtp_magnesium_coordination_sphere(gtp_pdb):
    """Rheb Mg2+: Ser20 OG, Thr38 OG1, and the GTP beta/gamma phosphates (1XTS)."""
    result = _analyze_quietly(ContactAnalyzer(), str(gtp_pdb), ligands=["GTP", "MG"])
    coordinated = {
        partner
        for partner, types in _partner_types(result, ligand="MG").items()
        if InteractionType.METAL in types
    }
    assert coordinated == {("SER", 20), ("THR", 38), ("GTP", 179)}


def test_halogen_bond_in_aldose_reductase():
    """IDD594 Br8 to Thr113 OG1 in 1US0 (2.97 Å), the paper's halogen bond."""
    from MDAnalysis import Universe

    from kinship.chemistry.ligand import install_ligand_chemistry, perceive_ligands
    from kinship.contacts.detectors import HalogenBondDetector

    universe = Universe(str(Path(__file__).resolve().parent / "1US0_LDT_site.pdb"))
    ligand = universe.select_atoms("resname LDT").residues
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the excerpt has no hydrogens
        chemistry = perceive_ligands(ligand)
    install_ligand_chemistry(universe, chemistry)
    assert chemistry[(320, "A")].halogen_donors == (("BR8", "C25"),)  # F9 and F14 are not donors

    detector = HalogenBondDetector()
    (bond,) = detector.detect(320, 113, universe, "A", "A")
    assert bond.interaction_type == InteractionType.HALOGEN_BOND
    assert bond.distance == pytest.approx(2.97, abs=0.01)
    assert bond.metadata["acceptor"] == "OG1"
    assert (bond.endpoint1.part, bond.endpoint2.part) == ("whole", "sc")
    # Trp111 and Cys303 sit as close to Br8, but side on.
    assert detector.detect(320, 111, universe, "A", "A") is None
    assert detector.detect(320, 303, universe, "A", "A") is None


def test_prepped_pqr_keeps_four_letter_residue_names(tmp_path):
    from MDAnalysis import Universe

    from kinship.preparation.prep_topology import load_prepped_universe, write_prepped_pqr

    universe = Universe(io_pdb([
        ("CA", "HISE", 1, (0.0, 0.0, 0.0), "C"),
        ("CA", "ASPH", 2, (3.8, 0.0, 0.0), "C"),
        ("C1", "LIG1", 3, (8.0, 0.0, 0.0), "C", "HETATM"),
    ]), format="PDB")
    universe.add_TopologyAttr("charges", np.zeros(3))
    path = write_prepped_pqr(universe, tmp_path / "prepped.pqr")
    reloaded = load_prepped_universe(path)
    assert list(reloaded.residues.resnames) == ["HISE", "ASPH", "LIG1"]
    assert set(reloaded.atoms.chainIDs) == {"A"}


def test_pymol_keeps_ligand_copies_in_different_chains_apart(tmp_path):
    from kinship.visualization import export_interactions_to_pymol

    interactions = [
        Interaction(
            Endpoint.from_residue("ATP", 401, chain=chain, part="whole", kind=MoleculeKind.LIGAND),
            Endpoint.from_residue("LYS", 2, chain=chain),
            InteractionType.HBOND,
        )
        for chain in ("A", "B")
    ]
    output = tmp_path / "copies.pml"
    export_interactions_to_pymol(interactions, output)
    script = output.read_text()
    for chain in ("A", "B"):
        assert (
            f"pseudoatom lig_ATP_401_{chain}, resi 401 and resn ATP and chain {chain} and not name H*"
            in script
        )
        assert f"lig_ATP_401_{chain}, resi 2 and chain {chain} and resn LYS and name CA" in script


# --- Ligand nodes in ProteinPathNetwork ----------------------------------------


@pytest.fixture(scope="module")
def gtp_path_network(gtp_pdb):
    from kinship.protein_path import ProteinPathNetwork

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ProteinPathNetwork.from_structure(gtp_pdb, ligands=["GTP", "MG"])


def test_path_network_adds_named_ligands_as_nodes(gtp_path_network):
    graph = gtp_path_network.to_networkx()
    assert gtp_path_network.metadata["ligand_nodes"] == ["GTP-179-A", "MG-178-A"]
    assert graph.nodes["GTP-179-A"]["kind"] == "ligand"
    assert graph.has_edge("GTP-179-A", "LYS-19-A")
    assert graph.has_edge("GTP-179-A", "MG-178-A")


def test_path_network_never_ranks_ligand_nodes(gtp_path_network, tmp_path):
    ligands = {"GTP-179-A", "MG-178-A"}
    ranked = gtp_path_network.rank_nodes()
    assert not ligands & set(ranked["node_id"])
    assert len(ranked) == len(gtp_path_network.get_residues())

    profile = gtp_path_network.communication_profile(sinks=["GTP"], n_null=10, seed=0)
    assert not ligands & set(profile["node_id"])
    assert "sink" not in set(profile["role"])  # the only sink is the ligand
    for path in gtp_path_network.communication_paths(["GTP"], top_n=3):
        assert path[-1] == "GTP-179-A"

    output = tmp_path / "communication.pml"
    gtp_path_network.visualize(str(output), sinks=["GTP"])
    written = {path.name: path.read_text() for path in (tmp_path / "visualization").glob("*.pml")}
    for name, script in written.items():
        if name.endswith("_residues.pml"):
            assert "GTP" not in script and "resn MG" not in script, name
        else:
            assert "pseudoatom lig_GTP_179_A" in script
            assert ", lig_GTP_179_A\n" in script  # paths end at the ligand marker


def test_ligand_nodes_carry_paths_but_are_not_sources():
    import networkx as nx

    from kinship.protein_path import sink_communication_profile

    graph = nx.path_graph(["a", "b", "c"])
    graph.add_node("L", kind="ligand", name="LIG")
    graph.add_edge("c", "L")
    profile = sink_communication_profile(graph, ["a"], n_null=0)
    assert set(profile["node_id"]) == {"a", "b", "c"}
    # Only c routes through b; nothing routes through c because L is not a source.
    assert profile.set_index("node_id").loc["c", "betweenness_st"] == 0.0

    bridge = nx.Graph([("x", "L"), ("L", "y")])
    bridge.nodes["L"].update(kind="ligand", name="LIG")
    profile = sink_communication_profile(bridge, ["LIG"], n_null=0)
    assert set(profile["node_id"]) == {"x", "y"}


def test_path_network_warns_about_contacts_with_unnamed_ligands(gtp_pdb, gtp_results):
    from kinship.protein_path import ProteinPathNetwork

    with pytest.warns(UserWarning, match="GTP-179-A"):
        network = ProteinPathNetwork.from_structure(gtp_pdb, gtp_results[(True, False)])
    assert not any(node.startswith("GTP") for node in network.to_networkx())


def test_motion_correlation_tracks_ligand_centers(tmp_path):
    from kinship.protein_path import residue_motion_correlation

    _, pdb, dcd = _fast_universe(tmp_path, n_frames=4)
    matrix = residue_motion_correlation(pdb, dcd, ligands=["LIG"], align=False)
    assert list(matrix.index) == ["ALA-1-A", "ALA-5-A", "LIG-99-A"]


def test_watcon_keeps_protein_contacts_unless_water_contacts_only(tmp_path):
    """Crystal-style waters (no hydrogens) still give water contacts alongside protein ones."""
    from kinship.watcon.watcon_network import WatConNetwork

    pdb = _write_pdb(tmp_path / "packed.pdb", [
        ("N", "ALA", 1, (0.0, 0.0, 0.0), "N"),
        ("CA", "ALA", 1, (1.5, 0.0, 0.0), "C"),
        ("C", "ALA", 1, (2.0, 1.4, 0.0), "C"),
        ("O", "ALA", 1, (1.5, 2.4, 0.0), "O"),
        ("CB", "ALA", 1, (2.0, -0.8, 1.2), "C"),
        ("H", "ALA", 1, (-0.6, -0.8, 0.0), "H"),
        ("N", "ALA", 10, (3.0, -1.0, 6.0), "N"),
        ("CA", "ALA", 10, (2.5, -0.8, 4.8), "C"),
        ("C", "ALA", 10, (3.5, -0.8, 7.5), "C"),
        ("O", "ALA", 10, (3.0, -0.8, 8.6), "O"),
        ("CB", "ALA", 10, (2.0, -0.8, 5.0), "C"),
        ("O", "HOH", 20, (1.5, 5.0, 0.0), "O", "HETATM"),
    ])

    def kinds(**options):
        network = WatConNetwork()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            network.add_structure("s", topology=str(pdb), **options)
        return {
            "water" if interaction.endpoint1.is_water or interaction.endpoint2.is_water else "protein"
            for interaction in network.results["s"].interactions
        }

    assert kinds() == {"protein", "water"}
    assert kinds(water_contacts_only=True) == {"water"}


# --- KIN alignment from MD topologies and side-by-side comparison --------------


def _residue_pdb(path, residues, chain=" "):
    """One CA per residue: residues is [(resname, resid), ...]."""
    return _write_pdb(path, [
        ("CA", name, number, (3.8 * index, 0.0, 0.0), "C", "ATOM", chain)
        for index, (name, number) in enumerate(residues)
    ])


def test_sequence_from_topology_follows_selection_order(tmp_path):
    from kinship.alignment.sequence_utils import sequence_from_topology

    pdb = _residue_pdb(tmp_path / "dimer.pdb", [("ALA", 1), ("LYS", 2), ("GLY", 3), ("TRP", 4)])
    assert sequence_from_topology(pdb).protein == "AKGW"
    read = sequence_from_topology(pdb, selection=["resid 3:4", "resid 1:2"])
    assert read.protein == "GWAK"
    assert read.nucleic == ""
    # No chain IDs in the file: chain A, as contact analysis labels it.
    assert read.residue_map == {1: ("GLY", 3, "A"), 2: ("TRP", 4, "A"), 3: ("ALA", 1, "A"), 4: ("LYS", 2, "A")}


def _two_structure_kin(tmp_path):
    from kinship.kin.kin_network import KINNetwork

    kin = KINNetwork()
    for name, residues in (("a", [("ALA", 1), ("LYS", 2), ("GLY", 3)]),
                           ("b", [("ALA", 5), ("LYS", 6), ("GLY", 7)])):
        pdb = _residue_pdb(tmp_path / f"{name}.pdb", residues)
        kin.add_structure(name, [], topology=str(pdb))
    return kin


def test_align_two_structures_pairwise_by_default_without_muscle(tmp_path, monkeypatch):
    import warnings

    from kinship.alignment import msa as msa_module

    def no_muscle(muscle_exe="muscle"):
        raise AssertionError("the default two-structure alignment must not look for MUSCLE")

    monkeypatch.setattr(msa_module, "find_muscle", no_muscle)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kin = _two_structure_kin(tmp_path).align()
    assert kin.metadata["alignment_method"] == "pairwise"
    assert kin.alignment.column("b", 6) == kin.alignment.column("a", 2)


def test_align_two_structures_with_muscle_when_asked(tmp_path, monkeypatch):
    from kinship.alignment import msa as msa_module

    if msa_module.find_muscle():
        kin = _two_structure_kin(tmp_path).align(aligner="muscle")
        assert kin.metadata["alignment_method"] == "muscle"
        assert kin.alignment.column("b", 6) == kin.alignment.column("a", 2)

    # Asked-for MUSCLE that is missing raises; it does not fall back.
    monkeypatch.setattr(msa_module, "find_muscle", lambda muscle_exe="muscle": None)
    with pytest.raises(RuntimeError, match="needs MUSCLE.*aligner='pairwise'"):
        _two_structure_kin(tmp_path).align(aligner="muscle")


def test_from_structures_passes_the_aligner_to_align(tmp_path, monkeypatch):
    from kinship.alignment import msa as msa_module
    from kinship.kin.kin_network import KINNetwork

    paths = []
    for name, residues in (("a", [("ALA", 1), ("LYS", 2), ("GLY", 3)]),
                           ("b", [("ALA", 5), ("LYS", 6), ("GLY", 7)])):
        paths.append(str(_residue_pdb(tmp_path / f"{name}.pdb", residues)))
    add_structure = KINNetwork.add_structure
    monkeypatch.setattr(
        KINNetwork, "add_structure",
        lambda self, structure_id, topology, **kwargs: add_structure(self, structure_id, [], topology=topology),
    )
    assert KINNetwork.from_structures(paths).metadata["alignment_method"] == "pairwise"
    monkeypatch.setattr(msa_module, "find_muscle", lambda muscle_exe="muscle": None)
    with pytest.raises(RuntimeError, match="needs MUSCLE"):
        KINNetwork.from_structures(paths, aligner="muscle")


def test_align_sequences_chooses_and_checks_the_aligner(monkeypatch):
    from kinship.alignment import msa as msa_module

    monkeypatch.setattr(msa_module, "find_muscle", lambda muscle_exe="muscle": None)
    three = {"a": "AKG", "b": "AKG", "c": "AKG"}
    with pytest.raises(RuntimeError, match="needs MUSCLE"):
        msa_module.align_sequences(three)
    with pytest.raises(ValueError, match="exactly two"):
        msa_module.align_sequences(three, aligner="pairwise")
    with pytest.raises(ValueError, match="aligner must be one of"):
        msa_module.align_sequences({"a": "AKG", "b": "AKG"}, aligner="clustal")
    assert msa_module.align_sequences({"a": "AKG", "b": "AKG"}, aligner="pairwise").method == "pairwise"


def test_kin_compare_lists_each_structure_side_by_side():
    first = [
        Interaction(Endpoint.from_residue("ALA", 1, chain="A"), Endpoint.from_residue("LYS", 2, chain="A"),
                    InteractionType.HBOND),
        Interaction(_ligand_endpoint("ATP", 300), Endpoint.from_residue("LYS", 2, chain="A"),
                    InteractionType.SALT_BRIDGE),
    ]
    second = [
        Interaction(Endpoint.from_residue("ALA", 1, chain="A"), Endpoint.from_residue("LYS", 2, chain="A"),
                    InteractionType.VDW),
        Interaction(Endpoint.from_residue("LYS", 2, chain="A"), Endpoint.from_residue("SER", 4, chain="A"),
                    InteractionType.HBOND),
    ]
    kin = _aligned_kin({"first": first, "second": second})
    table = kin.compare()
    rows = {(row.msa_pos1, row.msa_pos2): row for row in table.itertuples()}
    shared = rows[(1, 2)]
    assert (shared.present_in, shared.first_type, shared.second_type, shared.type_changed) == (
        "both", "hbond", "vdw", True
    )
    ligand = rows[(2, ("ligand", "ATP"))]
    assert (ligand.present_in, ligand.ligand, ligand.first, ligand.second) == (
        "first only", True, "LYS2-ATP300", "LYS2-ATP"
    )
    assert ligand.second_type == "" and ligand.first_occupancy == 1.0
    assert rows[(2, 4)].first == "LYS2-SER4"


def test_coordinate_file_falls_back_to_the_prepped_file(tmp_path):
    import shutil

    from MDAnalysis import Universe
    from MDAnalysisTests.datafiles import DCD, PSF

    from kinship.preparation.prep_topology import prepped_pdb_path, write_prepped_pdb
    from kinship.preparation.prep_topology import coordinate_file

    psf = tmp_path / "adk.psf"
    shutil.copy(PSF, psf)
    assert coordinate_file(str(psf)) is None  # a PSF has no coordinates
    write_prepped_pdb(Universe(PSF, DCD), prepped_pdb_path(str(psf)))
    assert coordinate_file(str(psf)) == prepped_pdb_path(str(psf))
