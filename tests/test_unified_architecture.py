import pytest
import numpy as np
import pandas as pd

from kinship.core import ContactResult, InteractionType
from kinship.contacts.detectors.base_pair import BasePairDetector
from kinship.core import MoleculeKind, Endpoint, Interaction
from kinship.kif import KIFNetwork
from kinship.kin import KINNetwork
from kinship.visualization import export_interactions_to_pymol, write_dual_pymol


def interaction(number1=1, number2=2, chain1="A", chain2="A"):
    return Interaction(
        endpoint1=Endpoint(MoleculeKind.PROTEIN, "ALA", number1, chain1, "sidechain"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "GLY", number2, chain2, "mainchain"),
        interaction_type=InteractionType.HBOND,
        distance=2.9,
    )


def test_interaction_identity_includes_chain_and_entity_kind():
    protein = interaction(chain2="A")
    other_chain = interaction(chain2="B")
    water = Interaction(
        endpoint1=protein.endpoint1,
        endpoint2=Endpoint(MoleculeKind.WATER, "HOH", 2, "A"),
        interaction_type=InteractionType.HBOND,
    )
    assert len({protein, other_chain, water}) == 3


def test_contact_result_exposes_canonical_observation_channel():
    interactions = [interaction(), interaction(3, 4)]
    result = ContactResult(
        interactions=interactions,
        scores=pd.DataFrame([[0.0, 1.0], [1.0, 1.0]], columns=["old-a", "old-b"]),
        scoring_type="binary",
    )
    assert list(result.canonical_scores.columns) == [
        value.key.to_token() for value in interactions
    ]
    result.add_score_channel("custom", pd.DataFrame([[0.2, 0.8]]))
    assert list(result.get_score_channel("custom").columns) == list(
        result.canonical_scores.columns
    )


@pytest.mark.parametrize("scoring_type", ["binary", "sigmoid"])
def test_interaction_occupancy_follows_the_scores(scoring_type):
    """Each interaction carries the fraction of frames it is present on."""
    interactions = [interaction(), interaction(3, 4), interaction(5, 6)]
    scores = pd.DataFrame(
        [[1.0, 0.0, 0.7], [1.0, 0.0, 0.0], [0.0, 0.4, 0.0], [1.0, 0.0, 0.0]],
        columns=[value.key.to_token() for value in interactions],
    )
    result = ContactResult(interactions=interactions, scores=scores, scoring_type=scoring_type)

    assert [value.occupancy for value in result.interactions] == [0.75, 0.25, 0.25]
    assert result.get_occupancies() == dict(zip(scores.columns, [0.75, 0.25, 0.25]))
    assert result.to_dataframe()["occupancy"].tolist() == [0.75, 0.25, 0.25]
    assert result.filter_by_occupancy(0.5).n_interactions == 1


def test_occupancy_of_a_shared_interaction_is_not_changed_by_another_result():
    """KIF builds one result per state from the same interactions."""
    shared = [interaction()]
    token = shared[0].key.to_token()
    full = ContactResult(shared, pd.DataFrame({token: [1.0, 1.0, 0.0, 0.0]}))
    first_state = ContactResult(shared, pd.DataFrame({token: [1.0, 1.0]}))
    second_state = ContactResult(shared, pd.DataFrame({token: [0.0, 0.0]}))

    assert full.interactions[0].occupancy == 0.5
    assert first_state.interactions[0].occupancy == 1.0
    assert second_state.interactions[0].occupancy == 0.0
    assert full.interactions[0].key == second_state.interactions[0].key


def test_scores_for_contact_pick_a_part():
    """mc, sc, and wc vdW contacts of one residue with a ligand are told apart by part."""
    ligand = Endpoint(MoleculeKind.LIGAND, "HL4", 300, "A", "whole")
    contacts = [
        Interaction(
            Endpoint(MoleculeKind.PROTEIN, "TRP", 40, "A", part), ligand, InteractionType.VDW
        )
        for part in ("mc", "sc", "wc")
    ]
    scores = pd.DataFrame(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        columns=[value.key.to_token() for value in contacts],
    )
    result = ContactResult(interactions=contacts, scores=scores)

    side_chain = result.get_scores_for_contact(
        res1_num=40, res2_num=300, interaction_type="vdw", res1_part="sc", res2_part="whole"
    )
    assert side_chain.tolist() == [0.0, 1.0, 0.0, 1.0]
    # Either residue order, parts following their residues.
    whole = result.get_scores_for_contact(res1_name="HL4", res2_name="TRP", res2_part="WC")
    assert whole.tolist() == [0.0, 0.0, 1.0, 0.0]
    assert result.get_scores_for_contact(res1_num=40, res1_part="bs") is None

    with pytest.warns(UserWarning, match=r"3 contacts match .*TRP40 HL4300 vdw sc-whole"):
        first = result.get_scores_for_contact(res1_num=40, res2_num=300)
    assert first.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_single_structure_keeps_given_occupancy():
    value = interaction()
    value.occupancy = 0.6
    result = ContactResult(interactions=[value], scores=None)

    assert result.interactions[0].occupancy == 0.6
    # Keyed like a trajectory's: by interaction key token.
    assert result.get_occupancies() == {value.key.to_token(): 0.6}


def test_network_facades_retain_contact_results_and_delegate_analysis():
    first = ContactResult(interactions=[interaction()])
    second = ContactResult(interactions=[interaction()])
    kin = KINNetwork("family")
    kin.add_result("first", first)
    kin.add_result("second", second)
    conservation = kin.analyze_conservation("identity")
    assert conservation.records[0].score == 1.0
    assert kin.results["first"] is first

    trajectory = ContactResult(
        interactions=[interaction()],
        scores=pd.DataFrame([[0.0], [0.5], [1.0]], columns=["legacy"]),
        scoring_type="sigmoid",
    )
    kif = KIFNetwork("trajectory")
    kif.add_result("trajectory", trajectory)
    kif.target_values = np.array([0.0, 1.0, 2.0])
    kif.target_type = "continuous"
    scores = kif.calculate_importance_scores("correlation")
    assert interaction().key.to_token() in scores


def test_shared_pymol_projection_is_entity_aware(tmp_path):
    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.NUCLEIC_ACID, "DA", 5, "N"),
        endpoint2=Endpoint(MoleculeKind.WATER, "HOH", 501, "W"),
        interaction_type=InteractionType.HBOND,
    )
    output = tmp_path / "network.pml"
    export_interactions_to_pymol([interaction_value], output)
    script = output.read_text()
    assert "name C4'" in script
    assert "resi 501 and chain W and resn HOH and name O*" in script


def test_pymol_ligand_selection_keeps_chain_and_places_sites(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(1.0, 2.0, 3.5),
            attributes={"site_id": 1001},
        ),
        interaction_type=InteractionType.VDW,
    )
    output = tmp_path / "ligand.pml"
    export_interactions_to_pymol([interaction_value], output)
    script = output.read_text()
    assert "pseudoatom lig_ATP_59_A, resi 59 and resn ATP and chain A and not name H*" in script
    assert "name CA" not in script
    assert "pseudoatom wcl_1001, pos=[1.000,2.000,3.500]" in script
    assert "distance water_interaction1, lig_ATP_59_A, wcl_1001" in script
    assert "show spheres, wcl_1001" in script
    assert "set sphere_color, white, wcl_1001" in script


def test_pymol_ligand_dash_uses_the_contact_heavy_atom(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A", atom="O2A"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "THR", 37, "X", atom="OG1"),
        interaction_type=InteractionType.HBOND,
    )
    output = tmp_path / "ligand.pml"
    export_interactions_to_pymol([interaction_value], output)
    script = output.read_text()
    assert 'resi 59 and chain A and resn ATP and name "O2A"' in script
    assert 'resi 37 and chain X and resn THR and name "OG1"' in script
    assert "lig_ATP_59" not in script
    assert "name CA" not in script


def test_water_ligand_dash_uses_atoms_that_contact_the_site(tmp_path):
    from MDAnalysis import Universe

    from kinship.watcon.ligand_atoms import assign_ligand_trajectory_atoms
    from kinship.core.endpoints import MoleculeKind

    pdb = tmp_path / "atp.pdb"
    pdb.write_text(
        _atom(1, "O2A", "ATP", "A", 59, (0.2, 0.0, 0.0))
        + _atom(2, "N1", "ATP", "A", 59, (0.4, 0.0, 0.0))
        + _atom(3, "C2", "ATP", "A", 59, (12.0, 0.0, 0.0))
        + _atom(4, "O", "WAT", "W", 1, (0.0, 0.0, 0.0))
        + "END\n"
    )
    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(0.0, 0.0, 0.0),
            attributes={"site_id": 1001},
        ),
        interaction_type=InteractionType.VDW,
    )
    pinned = assign_ligand_trajectory_atoms([interaction_value], Universe(str(pdb)))
    assert pinned[0].endpoint1.atom is None
    assert pinned[0].metadata["ligand_atoms"] == ["N1", "O2A"]
    script = tmp_path / "ligand.pml"
    export_interactions_to_pymol(pinned, script)
    text = script.read_text()
    assert 'name "O2A"' in text
    assert 'name "N1"' in text
    assert 'name "C2"' not in text
    assert "lig_ATP_59" not in text
    assert "wcl_1001" in text


def test_hbond_dash_uses_the_acceptor_not_a_closer_carbon(tmp_path):
    from MDAnalysis import Universe

    from kinship.watcon.ligand_atoms import assign_ligand_trajectory_atoms
    from kinship.core.endpoints import MoleculeKind

    pdb = tmp_path / "atp.pdb"
    pdb.write_text(
        _atom(1, "C2", "ATP", "A", 59, (1.4, 0.0, 0.0))
        + _atom(2, "O2A", "ATP", "A", 59, (2.8, 0.0, 0.0))
        + _atom(3, "O", "WAT", "W", 1, (0.0, 0.0, 0.0))
        + _atom(4, "H1", "WAT", "W", 1, (0.96, 0.0, 0.0))
        + "END\n"
    )
    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(0.0, 0.0, 0.0),
        ),
        interaction_type=InteractionType.HBOND,
    )
    pinned = assign_ligand_trajectory_atoms([interaction_value], Universe(str(pdb)))
    assert pinned[0].metadata["ligand_atoms"] == ["O2A"]


def test_hbond_site_does_not_shrink_the_water_selection(tmp_path):
    from MDAnalysis import Universe

    from kinship.watcon.ligand_atoms import assign_ligand_trajectory_atoms
    from kinship.core.endpoints import MoleculeKind

    pdb = tmp_path / "atp.pdb"
    pdb.write_text(
        _atom(1, "O2A", "ATP", "A", 59, (2.8, 0.0, 0.0))
        + _atom(2, "N1", "ATP", "A", 59, (10.2, 0.0, 0.0))
        + _atom(3, "O", "WAT", "W", 1, (0.0, 0.0, 0.0))
        + _atom(4, "H1", "WAT", "W", 1, (0.96, 0.0, 0.0))
        + _atom(5, "O", "WAT", "W", 2, (10.0, 0.0, 0.0))
        + "END\n"
    )
    hbond = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE, "WCL", 1001, coordinate=(0.0, 0.0, 0.0)
        ),
        interaction_type=InteractionType.HBOND,
    )
    contact = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE, "WCL", 1002, coordinate=(10.0, 0.0, 0.0)
        ),
        interaction_type=InteractionType.VDW,
    )
    pinned = assign_ligand_trajectory_atoms([hbond, contact], Universe(str(pdb)))
    assert pinned[0].metadata["ligand_atoms"] == ["O2A"]
    assert pinned[1].metadata["ligand_atoms"] == ["N1"]


def test_water_ligand_dash_matches_lowercase_ligand_resname(tmp_path):
    from MDAnalysis import Universe

    from kinship.watcon.ligand_atoms import assign_ligand_trajectory_atoms
    from kinship.core.endpoints import MoleculeKind

    pdb = tmp_path / "atp.pdb"
    pdb.write_text(
        _atom(1, "O2A", "atp", "A", 59, (0.2, 0.0, 0.0))
        + _atom(2, "C2", "atp", "A", 59, (12.0, 0.0, 0.0))
        + _atom(3, "O", "WAT", "W", 1, (0.0, 0.0, 0.0))
        + "END\n"
    )
    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(0.0, 0.0, 0.0),
        ),
        interaction_type=InteractionType.VDW,
    )
    pinned = assign_ligand_trajectory_atoms([interaction_value], Universe(str(pdb)))
    assert pinned[0].metadata["ligand_atoms"] == ["O2A"]


def test_hbond_heavy_atoms_are_not_carbon():
    from kinship.ligand.ligand_analyzer import _contact_heavy_atoms

    ligand_atom, protein_atom = _contact_heavy_atoms(
        [(0, 0), (1, 1)],
        ["C", "O"],
        ["O", "N"],
        [-8.0, -3.0],
        ["C2", "O2G"],
        ["O", "N"],
        heavy_elements={"N", "O", "F", "S"},
    )
    assert ligand_atom == "O2G"
    assert protein_atom == "N"


def test_contact_heavy_atoms_skip_hydrogens():
    from kinship.ligand.ligand_analyzer import _contact_heavy_atoms

    ligand_atom, protein_atom = _contact_heavy_atoms(
        [(0, 0), (1, 1), (2, 2)],
        ["H", "N", "O"],
        ["O", "H", "N"],
        [-5.0, -4.0, -1.0],
        ["H1", "N6", "O2A"],
        ["OG1", "HG1", "N"],
    )
    assert ligand_atom == "O2A"
    assert protein_atom == "N"


def test_contact_heavy_atoms_follow_hydrogen_to_its_parent():
    import numpy as np
    from kinship.ligand.ligand_analyzer import _contact_heavy_atoms

    ligand_atom, protein_atom = _contact_heavy_atoms(
        [(0, 0), (2, 2)],
        ["H", "O"],
        ["H", "N"],
        [-8.0, -1.0],
        ["H1", "N6", "O2A"],
        ["HG1", "OG1", "N"],
        ligand_elements=["H", "N", "O"],
        protein_elements=["H", "O", "N"],
        ligand_coordinates=np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [4.0, 0.0, 0.0]]),
        protein_coordinates=np.array([[2.0, 0.0, 0.0], [2.9, 0.0, 0.0], [6.0, 0.0, 0.0]]),
    )
    assert ligand_atom == "N6"
    assert protein_atom == "OG1"


def test_pymol_protein_ligand_dash_does_not_use_ligand_ca(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "THR", 37, "X"),
        interaction_type=InteractionType.HBOND,
    )
    interactions_path, residues_path = write_dual_pymol(
        tmp_path / "ligand.pml",
        interactions=[interaction_value],
    )
    dashes = interactions_path.read_text()
    assert "pseudoatom lig_ATP_59_A, resi 59 and resn ATP and chain A and not name H*" in dashes
    assert (
        "distance interaction1, lig_ATP_59_A, "
        "resi 37 and chain X and resn THR and name CA"
    ) in dashes
    assert dashes.count("distance interaction1") == 1
    spheres = residues_path.read_text()
    assert "lig_ATP_59" not in spheres
    assert "resi 59 and name CA" not in spheres
    assert "show spheres, resi 37 and chain X and resn THR and name CA" in spheres


def test_pymol_residue_file_draws_water_sites_as_spheres(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    interaction_value = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "atp", 59, "A"),
        endpoint2=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(1.0, 2.0, 3.5),
        ),
        interaction_type=InteractionType.VDW,
    )
    _interactions_path, residues_path = write_dual_pymol(
        tmp_path / "sites.pml",
        interactions=[interaction_value],
    )
    spheres = residues_path.read_text()
    assert "pseudoatom wcl_1001, pos=[1.000,2.000,3.500]" in spheres
    assert "show spheres, wcl_1001" in spheres
    assert "set sphere_color, white, wcl_1001" in spheres
    # Placed after the script-wide red default, so the site stays white
    assert spheres.index("set sphere_color, white, wcl_1001") > spheres.index("set sphere_color, red\n")


def test_same_score_draws_the_same_radius_on_residues_waters_and_sites(tmp_path):
    """PyMOL radius is vdw × sphere_scale: 1.7 Å on a CA, 1.52 on a water O, 1.0 on a site."""
    from kinship.visualization.pymol_export import (
        SPHERE_REFERENCE_VDW,
        WATER_SITE_VDW,
        export_residue_spheres_to_pymol,
    )

    residue = Endpoint.from_residue("ALA", 1, chain="A")
    water = Endpoint.from_residue("HOH", 10, chain="A", water_info={"water_id": 10})
    site = Endpoint(MoleculeKind.WATER_SITE, "WCL", 1001, coordinate=(3.0, 0.0, 0.0))
    low = Endpoint.from_residue("ALA", 2, chain="A")
    output = tmp_path / "spheres.pml"
    export_residue_spheres_to_pymol({residue: 0.8, water: 0.8, site: 0.8, low: 0.2}, str(output))
    script = output.read_text()

    scales = {
        line.rsplit(", ", 1)[1]: float(line.split(", ")[1])
        for line in script.splitlines()
        if line.startswith("set sphere_scale, ")
    }
    radii = {
        "residue": scales["resi 1 and chain A and resn ALA and name CA"] * SPHERE_REFERENCE_VDW,
        "water": scales["resi 10 and chain A and resn HOH and name O*"] * 1.52,
        "site": scales["wcl_1001"] * WATER_SITE_VDW,
    }
    assert radii["residue"] == pytest.approx(SPHERE_REFERENCE_VDW, abs=1e-3)
    assert radii["water"] == pytest.approx(radii["residue"], abs=1e-3)
    assert radii["site"] == pytest.approx(radii["residue"], abs=1e-3)
    assert f"name=O, vdw={WATER_SITE_VDW}" in script


def _dash_radius(script: str, name: str) -> float:
    """Radius of dash ``name``; water dashes are named ``water_<name>``."""
    prefix = "set dash_radius, "
    for line in script.splitlines():
        if line.startswith(prefix) and line.endswith((f", {name}", f", water_{name}")):
            return float(line[len(prefix):].split(",", 1)[0])
    raise AssertionError(f"{name} has no dash radius")


def test_interaction_dashes_scale_within_ligand_and_occupancy(tmp_path):
    weak_ligand = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A", atom="O2A"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "THR", 37, "X", atom="OG1"),
        interaction_type=InteractionType.HBOND,
        metadata={"source": "ligand_analysis", "total_energy": -1.0},
    )
    strong_ligand = Interaction(
        endpoint1=Endpoint(MoleculeKind.OTHER, "ATP", 59, "A", atom="N6"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "SER", 31, "X", atom="OG"),
        interaction_type=InteractionType.HBOND,
        metadata={"source": "ligand_analysis", "total_energy": -10.0},
    )
    rare_water = Interaction(
        endpoint1=Endpoint(
            MoleculeKind.WATER_SITE, "WCL", 1001, coordinate=(1.0, 2.0, 3.0)
        ),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "ALA", 10, "X"),
        interaction_type=InteractionType.VDW,
        occupancy=0.1,
    )
    common_water = Interaction(
        endpoint1=Endpoint(
            MoleculeKind.WATER_SITE, "WCL", 1002, coordinate=(1.0, 2.0, 4.0)
        ),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "ALA", 11, "X"),
        interaction_type=InteractionType.VDW,
        occupancy=1.0,
    )
    output = tmp_path / "scaled.pml"
    export_interactions_to_pymol(
        [weak_ligand, strong_ligand, rare_water, common_water],
        output,
    )
    script = output.read_text()
    assert _dash_radius(script, "interaction1") == _dash_radius(script, "interaction3")
    assert _dash_radius(script, "interaction2") == _dash_radius(script, "interaction4")
    assert _dash_radius(script, "interaction2") > _dash_radius(script, "interaction1")
    assert "# score: ligand 10" in script
    assert "# score: occupancy 0.1" in script


def test_water_importance_scales_site_dashes(tmp_path):
    low = Interaction(
        endpoint1=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1001,
            coordinate=(0.0, 0.0, 0.0),
            attributes={"site_id": 1001},
        ),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "ALA", 10, "X"),
        interaction_type=InteractionType.HBOND,
        occupancy=1.0,
    )
    high = Interaction(
        endpoint1=Endpoint(
            MoleculeKind.WATER_SITE,
            "WCL",
            1002,
            coordinate=(0.0, 0.0, 1.0),
            attributes={"site_id": 1002},
        ),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "ALA", 11, "X"),
        interaction_type=InteractionType.HBOND,
        occupancy=1.0,
    )
    output = tmp_path / "importance.pml"
    export_interactions_to_pymol([low, high], output, scores={"1001": 0.1, "1002": 0.9})
    script = output.read_text()
    assert _dash_radius(script, "interaction2") > _dash_radius(script, "interaction1")
    assert "# score: water 0.9" in script


def test_visualize_writes_interaction_and_residue_pymol_files(tmp_path):
    from kinship.core.interaction_network import InteractionNetwork

    network = InteractionNetwork("demo")
    network.add_interaction(interaction())
    interactions_path, residues_path = write_dual_pymol(
        tmp_path / "network.pml",
        interactions=network.interactions,
    )
    assert interactions_path.name == "network_occupancy_interactions.pml"
    assert residues_path.name == "network_occupancy_residues.pml"
    assert interactions_path.parent.name == "visualization"
    assert interactions_path.read_text().startswith("# Score: Occupancy:")
    assert "distance interaction" in interactions_path.read_text()
    spheres = residues_path.read_text()
    assert "show spheres, resi" in spheres
    assert "set sphere_scale" in spheres
    assert "name CA" in spheres
    assert "All_Spheres" in spheres
    assert "set sphere_color, red" in spheres

    network.visualize(str(tmp_path / "from_network.pml"))
    viz = tmp_path / "visualization"
    assert (viz / "from_network_occupancy_interactions.pml").exists()
    assert (viz / "from_network_occupancy_residues.pml").exists()
    assert not (tmp_path / "from_network.pml").exists()


def _atom(serial, name, residue, chain, resid, xyz):
    x, y, z = xyz
    element = name[0]
    return (
        f"ATOM  {serial:5d} {name:^4s} {residue:>3s} {chain}{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}\n"
    )


def test_detailed_base_pair_detection(tmp_path):
    # Two Watson–Crick hydrogen bonds: A N6-H61···O4 T and T N3-H3···N1 A.
    pdb = tmp_path / "dna.pdb"
    pdb.write_text(
        _atom(1, "N6", "DA", "A", 1, (0, 0, 0))
        + _atom(2, "H61", "DA", "A", 1, (0, 0, 1.01))
        + _atom(3, "N1", "DA", "A", 1, (0, 1, 0))
        + _atom(4, "O4", "DT", "B", 2, (0, 0, 3))
        + _atom(5, "N3", "DT", "B", 2, (0, 1, 3))
        + _atom(6, "H3", "DT", "B", 2, (0, 1, 1.99))
        + "END\n"
    )
    from MDAnalysis import Universe

    detected = BasePairDetector().detect(1, 2, Universe(str(pdb)))
    assert detected and detected[0].interaction_type == InteractionType.BASE_PAIR
    assert detected[0].metadata["atoms"] == ["N3-N1", "N6-O4"]
    assert {detected[0].endpoint1.part, detected[0].endpoint2.part} == {"bs"}


def test_base_pair_needs_hydrogen_bonds_not_just_close_polar_atoms(tmp_path):
    # The same heavy atoms without hydrogens, as two stacked bases might sit.
    pdb = tmp_path / "stack.pdb"
    pdb.write_text(
        _atom(1, "N6", "DA", "A", 1, (0, 0, 0))
        + _atom(2, "N1", "DA", "A", 1, (0, 1, 0))
        + _atom(3, "O4", "DT", "B", 2, (0, 0, 3))
        + _atom(4, "N3", "DT", "B", 2, (0, 1, 3))
        + "END\n"
    )
    from MDAnalysis import Universe

    assert BasePairDetector().detect(1, 2, Universe(str(pdb))) is None


def test_named_channels_round_trip_json(tmp_path):
    value = interaction()
    result = ContactResult(
        interactions=[value],
        scores=pd.DataFrame([[1.0]], columns=["legacy"]),
    )
    result.add_score_channel("importance", pd.DataFrame([[0.75]]))
    path = tmp_path / "result.json"
    result.save(path)
    loaded = ContactResult.load(path)
    assert loaded.get_score_channel("importance").iloc[0, 0] == 0.75
    assert loaded.interactions[0].endpoint1 == value.endpoint1


def test_pymol_water_contacts_are_their_own_group(tmp_path):
    from kinship.core.endpoints import MoleculeKind

    protein = Interaction(
        endpoint1=Endpoint(MoleculeKind.PROTEIN, "LYS", 10, "A"),
        endpoint2=Endpoint(MoleculeKind.PROTEIN, "ASP", 40, "A"),
        interaction_type=InteractionType.SALT_BRIDGE,
    )
    water = Interaction(
        endpoint1=Endpoint(MoleculeKind.PROTEIN, "SER", 12, "A"),
        endpoint2=Endpoint(MoleculeKind.WATER_SITE, "WCL", 1001, coordinate=(1.0, 2.0, 3.0)),
        interaction_type=InteractionType.HBOND,
    )
    output = tmp_path / "groups.pml"
    export_interactions_to_pymol([protein, water], output)
    script = output.read_text()
    assert "distance interaction1, " in script
    assert "distance water_interaction2, " in script
    assert "group Solute_Interactions, interaction*" in script
    assert "group Water_Interactions, water_interaction* wcl_*" in script
    assert "group All_Interactions, Solute_Interactions Water_Interactions" in script

    export_interactions_to_pymol([protein], output)
    script = output.read_text()
    assert "Water_Interactions" not in script
    assert "group All_Interactions, Solute_Interactions" in script
